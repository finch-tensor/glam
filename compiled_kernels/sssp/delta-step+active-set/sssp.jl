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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13917 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13918, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{true, Bool}(true)
        v5 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_84d6c851ba53401ba1fe63b81555893c_scalars(v0,v1,v2,v3,v4,v5,v7,v8)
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

function kernel_84d6c851ba53401ba1fe63b81555893c(v0, v1, v2, v3, v4, v5, v7, v8)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_84d6c851ba53401ba1fe63b81555893c_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: #delta#13889, #start#13890, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = 1
    Finch.@finch_kernel function kernel_e8bdaf6e9d19406eb3b1cafa7db11477_scalars(v0,v1,v2,v3,v4)
        v2[] := 2.0
        v3 .= Inf
        for v7 = 1:v4
            v3[] <<min>>= v0[v7]
        end
        return v2,v3,v0,v1
    end
end)

function kernel_e8bdaf6e9d19406eb3b1cafa7db11477(v0, v1, v2, v3, v4)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_results = kernel_e8bdaf6e9d19406eb3b1cafa7db11477_scalars(v0, v1, glam_s_v2, glam_s_v3, v4)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13891 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13892 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13899 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13916 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13891, #condition#13916, #delta#13889, #init_arg#13892, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_9d96930d471b43d1a882a90fc1338125_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

function kernel_9d96930d471b43d1a882a90fc1338125(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{true, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_9d96930d471b43d1a882a90fc1338125_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #D_bucket#13891 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13904 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13901 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13906 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13891, #D_reached#13904, #bucket#13900, #condition#13906, #delta#13889, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_bae38b4a86d34e6085c4faa6bb3cdb95_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

function kernel_bae38b4a86d34e6085c4faa6bb3cdb95(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_bae38b4a86d34e6085c4faa6bb3cdb95_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13928 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13920_in_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13920_nnz_count#13945 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_in_dense#13944, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #changed#13928, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G, ##active#13920_nnz_count#13945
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
    Finch.@finch_kernel function kernel_b7ce50b547f44b718f20372e80b2fa74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_b7ce50b547f44b718f20372e80b2fa74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_b7ce50b547f44b718f20372e80b2fa74_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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
# arguments: ##active#13920_stored#13960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13961 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_size#13959 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_est#13963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_use_dense#13958 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_use_dense#13958, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_ed169e7fc7a94ca4bdee7d8da00dfd07_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_ed169e7fc7a94ca4bdee7d8da00dfd07(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_ed169e7fc7a94ca4bdee7d8da00dfd07_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_nnz_count#13957 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13904_new#13927_alt#13954, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G, ###D_reached#13904_new#13927_nnz_count#13957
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
    Finch.@finch_kernel function kernel_33c9cddb4a9a401c860b235d79db740d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_33c9cddb4a9a401c860b235d79db740d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_33c9cddb4a9a401c860b235d79db740d_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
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
# arguments: ###D_reached#13904_new#13927_stored#13964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_size#13965 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_use_dense#13958 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13904_new#13927_to_sparse#13966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_to_sparse#13966, ###D_reached#13904_new#13927_use_dense#13958, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_627ac8c30461411c9f5cfaf9ef9ef6f9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * v1[]))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_627ac8c30461411c9f5cfaf9ef9ef6f9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_627ac8c30461411c9f5cfaf9ef9ef6f9_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_use_dense#13958 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_use_dense#13958, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_9bb4fcb38c3946b1bd559b90243ffafe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_9bb4fcb38c3946b1bd559b90243ffafe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_9bb4fcb38c3946b1bd559b90243ffafe_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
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
# arguments: #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_use_dense#13958 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_use_dense#13958, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_19fccf22557342959326e992bbcb65ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_19fccf22557342959326e992bbcb65ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_19fccf22557342959326e992bbcb65ff_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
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
# arguments: ###D_reached#13904_new#13927_use_dense#13958 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_8e5052820f8a4a15942483536abbf6fc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_8e5052820f8a4a15942483536abbf6fc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_8e5052820f8a4a15942483536abbf6fc_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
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
# arguments: ###active#13920_alt#13942_stored#13969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13970 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_size#13968 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_est#13972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_use_dense#13967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_use_dense#13967, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_2712f8e0a6aa46faa2f37d9cef938d1e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_2712f8e0a6aa46faa2f37d9cef938d1e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_2712f8e0a6aa46faa2f37d9cef938d1e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_nnz_count#13957 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13904_new#13927_alt#13954, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G, ###D_reached#13904_new#13927_nnz_count#13957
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
    Finch.@finch_kernel function kernel_6d732b41544a45d7b4478fdf9fa20be5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_6d732b41544a45d7b4478fdf9fa20be5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_6d732b41544a45d7b4478fdf9fa20be5_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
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
# arguments: ###D_reached#13904_new#13927_stored#13973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_size#13974 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_use_dense#13967 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13904_new#13927_to_sparse#13975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_to_sparse#13975, ###D_reached#13904_new#13927_use_dense#13967, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
# reuses kernel_627ac8c30461411c9f5cfaf9ef9ef6f9

# block kernel 14
# arguments: ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_use_dense#13967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_use_dense#13967, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
# reuses kernel_9bb4fcb38c3946b1bd559b90243ffafe

# block kernel 15
# arguments: ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_use_dense#13967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_use_dense#13967, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_21b9f1de388a4bef9c3ba3d5320fc56a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_21b9f1de388a4bef9c3ba3d5320fc56a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_21b9f1de388a4bef9c3ba3d5320fc56a_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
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
# arguments: ###D_reached#13904_new#13927_use_dense#13967 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
# reuses kernel_8e5052820f8a4a15942483536abbf6fc

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_702efa2b060343cf811ea198560aff47_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_702efa2b060343cf811ea198560aff47(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_702efa2b060343cf811ea198560aff47_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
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
# arguments: ###D_reached#13904_new#13927_stored#13948 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13920_size#13947 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_est#13949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_b9626c98bcfa42518418a36e8b7fbee3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_b9626c98bcfa42518418a36e8b7fbee3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_b9626c98bcfa42518418a36e8b7fbee3_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_nnz_count#13945 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G, ##active#13920_nnz_count#13945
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
    Finch.@finch_kernel function kernel_3f620b87bedc416690a4d0bb3c1a6d9f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_3f620b87bedc416690a4d0bb3c1a6d9f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_3f620b87bedc416690a4d0bb3c1a6d9f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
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
# arguments: ##active#13920_stored#13950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13920_size#13951 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13920_to_sparse#13952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_to_sparse#13952, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_5d5f4129868b4bec90f09ecc64a28b3b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v18,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_5d5f4129868b4bec90f09ecc64a28b3b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_5d5f4129868b4bec90f09ecc64a28b3b_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_cd66f2438f4f4cefae97feb84bf11790_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_cd66f2438f4f4cefae97feb84bf11790(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_cd66f2438f4f4cefae97feb84bf11790_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16)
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
# arguments: ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_d34f8b9215e240eab76af617d35c3449_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_d34f8b9215e240eab76af617d35c3449(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_d34f8b9215e240eab76af617d35c3449_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_141f500bd1e4418ebd4f71e6e633b0d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_141f500bd1e4418ebd4f71e6e633b0d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_141f500bd1e4418ebd4f71e6e633b0d7_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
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
# arguments: ###D_reached#13904_new#13927_stored#13948 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13920_size#13947 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_est#13949 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
# reuses kernel_b9626c98bcfa42518418a36e8b7fbee3

# block kernel 25
# arguments: ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_nnz_count#13945 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G, ##active#13920_nnz_count#13945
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
    Finch.@finch_kernel function kernel_04d690d5cd754b62bfe40a8ce91fedd6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_04d690d5cd754b62bfe40a8ce91fedd6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_04d690d5cd754b62bfe40a8ce91fedd6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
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
# arguments: ##active#13920_stored#13950 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13920_size#13951 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13920_to_sparse#13952 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_to_sparse#13952, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
# reuses kernel_5d5f4129868b4bec90f09ecc64a28b3b

# block kernel 27
# arguments: #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
# reuses kernel_cd66f2438f4f4cefae97feb84bf11790

# block kernel 28
# arguments: ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_bd6f8a04925f49cab8c5a90bfbf3bc3a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_bd6f8a04925f49cab8c5a90bfbf3bc3a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_bd6f8a04925f49cab8c5a90bfbf3bc3a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: ##active#13920_use_dense#13946 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_in_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_in_dense#13944, ##active#13920_use_dense#13946, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_5e35e19fb6d24171a640f16e5a9c8212_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_5e35e19fb6d24171a640f16e5a9c8212(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_5e35e19fb6d24171a640f16e5a9c8212_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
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
# arguments: #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13920_in_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13928 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_in_dense#13944, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #changed#13928, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_e53b7538df6743a3a90a64c30d7fa217_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_e53b7538df6743a3a90a64c30d7fa217(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_e53b7538df6743a3a90a64c30d7fa217_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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
# arguments: ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13902 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13903 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13891_prev#13919 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_in_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13920 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13928 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_bucket#13891_prev#13919, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_in_dense#13944, #G_stored#13962, #G_stored#13971, #active#13920, #bucket#13900, #changed#13928, #delta#13889, #hi#13903, #lo#13902, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_67027ca8d15a49feb48bb14fb2fe5682_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_67027ca8d15a49feb48bb14fb2fe5682(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_67027ca8d15a49feb48bb14fb2fe5682_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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
# arguments: ##active#13920_in_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13920_in_alt#13953 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_dense#13956, ##D_reached#13904_new#13927, ##active#13920_alt#13942, ##active#13920_in_alt#13953, #G_stored#13962, #G_stored#13971, #bucket#13900, #delta#13889, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_7b38fc1a16a848c0b7e75271b8208b91_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_7b38fc1a16a848c0b7e75271b8208b91(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_7b38fc1a16a848c0b7e75271b8208b91_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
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
# arguments: ###D_reached#13904_new#13927_in_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13904_new#13927_in_alt#13976 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ###D_reached#13904_new#13927_in_alt#13976, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #bucket#13900, #delta#13889, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_fee69cc27c4441c28d686cb50ee46dd0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_fee69cc27c4441c28d686cb50ee46dd0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_fee69cc27c4441c28d686cb50ee46dd0_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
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
# arguments: ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13904_new#13927_nnz_count#13957 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13904_new#13927_alt#13954, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #bucket#13900, #delta#13889, #start#13890, D, G, ###D_reached#13904_new#13927_nnz_count#13957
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
    Finch.@finch_kernel function kernel_df492c51ce4e43d78048c973d0db4f90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_df492c51ce4e43d78048c973d0db4f90(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_df492c51ce4e43d78048c973d0db4f90_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 35
# arguments: #bucket#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13904_new#13927_alt#13954 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13904_new#13927 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13920_alt#13942 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13962 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13901 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13906 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13904_new#13927_alt#13954, ##D_reached#13904_new#13927, ##active#13920_alt#13942, #G_stored#13962, #G_stored#13971, #bucket#13900, #condition#13906, #delta#13889, #start#13890, D, G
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
    Finch.@finch_kernel function kernel_dfa6f844a08d48fbb1ab43fe680e1045_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_dfa6f844a08d48fbb1ab43fe680e1045(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_dfa6f844a08d48fbb1ab43fe680e1045_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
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
# arguments: #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13891 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13892 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_bucket#13891, #G_H#13896, #G_L#13893, #delta#13889, #init_arg#13892, #start#13890, D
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
    Finch.@finch_kernel function kernel_35331c4fb0a14bb1bc3300efab4218ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

function kernel_35331c4fb0a14bb1bc3300efab4218ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_results = kernel_35331c4fb0a14bb1bc3300efab4218ac_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: #D_bucket#13891 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13911 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13908 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13891, #D_reached#13911, #G_H#13896, #G_L#13893, #bucket#13907, #condition#13915, #delta#13889, #start#13890, D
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
    Finch.@finch_kernel function kernel_8473435fb5ab4d97ae54158db3d2bccd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

function kernel_8473435fb5ab4d97ae54158db3d2bccd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_8473435fb5ab4d97ae54158db3d2bccd_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 38
# arguments: #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13933 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13922_in_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13922_nnz_count#13980 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_in_dense#13979, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #changed#13933, #delta#13889, #hi#13910, #lo#13909, #start#13890, D, ##active#13922_nnz_count#13980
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
    Finch.@finch_kernel function kernel_bc70366cb4714431abcf3351d2b6b421_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_bc70366cb4714431abcf3351d2b6b421(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_bc70366cb4714431abcf3351d2b6b421_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19)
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
# arguments: ##active#13922_stored#13995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_size#13996 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_size#13994 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_est#13998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_use_dense#13993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_use_dense#13993, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_88478c66c712478188ddd1f8d60939ed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v19[] := (v18[] > (0.04 * v3[]))
        return v4,v19,v5,v6,v2,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_88478c66c712478188ddd1f8d60939ed(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_88478c66c712478188ddd1f8d60939ed_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_nnz_count#13992 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13911_new#13932_alt#13989, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D, ###D_reached#13911_new#13932_nnz_count#13992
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
    Finch.@finch_kernel function kernel_47c987b874bb4b8fbad3df3f3187133c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_47c987b874bb4b8fbad3df3f3187133c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_47c987b874bb4b8fbad3df3f3187133c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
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
# arguments: ###D_reached#13911_new#13932_stored#13999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_size#14000 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_use_dense#13993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13911_new#13932_to_sparse#14001 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_to_sparse#14001, ###D_reached#13911_new#13932_use_dense#13993, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_4a9db4772451490ab3f9716ab54676ca_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v18,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_4a9db4772451490ab3f9716ab54676ca(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_4a9db4772451490ab3f9716ab54676ca_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_use_dense#13993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_use_dense#13993, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_d19fcb9aedfd4746810492b3fc36f27a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_d19fcb9aedfd4746810492b3fc36f27a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_d19fcb9aedfd4746810492b3fc36f27a_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13911_new#13932_use_dense#13993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_use_dense#13993, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_7160a43a3dbb43a693d88ee542f58717_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_7160a43a3dbb43a693d88ee542f58717(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_7160a43a3dbb43a693d88ee542f58717_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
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
# arguments: ###D_reached#13911_new#13932_use_dense#13993 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_284781e8c9414805b5900f6c3e31b3e2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_284781e8c9414805b5900f6c3e31b3e2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_284781e8c9414805b5900f6c3e31b3e2_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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
# arguments: ###active#13922_alt#13977_stored#14004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_size#14005 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_size#14003 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_est#14007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_use_dense#14002, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_4147e4f6d7a645708a7edeae1c70e230_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v19[] := (v18[] > (0.04 * v3[]))
        return v4,v19,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_4147e4f6d7a645708a7edeae1c70e230(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_4147e4f6d7a645708a7edeae1c70e230_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_nnz_count#13992 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13911_new#13932_alt#13989, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D, ###D_reached#13911_new#13932_nnz_count#13992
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
    Finch.@finch_kernel function kernel_17f3c667e0a743efbc3163512c271f3c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_17f3c667e0a743efbc3163512c271f3c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_17f3c667e0a743efbc3163512c271f3c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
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
# arguments: ###D_reached#13911_new#13932_stored#14008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_size#14009 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13911_new#13932_to_sparse#14010 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_to_sparse#14010, ###D_reached#13911_new#13932_use_dense#14002, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
# reuses kernel_4a9db4772451490ab3f9716ab54676ca

# block kernel 48
# arguments: ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_use_dense#14002, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
# reuses kernel_d19fcb9aedfd4746810492b3fc36f27a

# block kernel 49
# arguments: ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13911_new#13932_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_use_dense#14002, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_70d6ea6d72e645cf98c4e468f95fda8f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_70d6ea6d72e645cf98c4e468f95fda8f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_70d6ea6d72e645cf98c4e468f95fda8f_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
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
# arguments: ###D_reached#13911_new#13932_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
# reuses kernel_284781e8c9414805b5900f6c3e31b3e2

# block kernel 51
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_6dca4d7b2246415a978738f918897587_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_6dca4d7b2246415a978738f918897587(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_6dca4d7b2246415a978738f918897587_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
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
# arguments: ###D_reached#13911_new#13932_stored#13983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_size#13982 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_est#13984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_1b0c399afa23420994321a1e282349cb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_1b0c399afa23420994321a1e282349cb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_1b0c399afa23420994321a1e282349cb_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_nnz_count#13980 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D, ##active#13922_nnz_count#13980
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
    Finch.@finch_kernel function kernel_1b3599f3219f4ff2b60099d19bd3b837_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_1b3599f3219f4ff2b60099d19bd3b837(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_1b3599f3219f4ff2b60099d19bd3b837_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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
# arguments: ##active#13922_stored#13985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_size#13986 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13922_to_sparse#13987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_to_sparse#13987, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_d4a3550abd3944a88ead8a127b24e24d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v19,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_d4a3550abd3944a88ead8a127b24e24d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_d4a3550abd3944a88ead8a127b24e24d_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_890615be8c8a4b4696fa7b2fe4e9907b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_890615be8c8a4b4696fa7b2fe4e9907b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_890615be8c8a4b4696fa7b2fe4e9907b_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17)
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
# arguments: ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_246612df5fe1490eaf7f9bd2528b493d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_246612df5fe1490eaf7f9bd2528b493d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_246612df5fe1490eaf7f9bd2528b493d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_55b134d8fc3b4c05a02de29f690bda58_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_55b134d8fc3b4c05a02de29f690bda58(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_55b134d8fc3b4c05a02de29f690bda58_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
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
# arguments: ###D_reached#13911_new#13932_stored#13983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_size#13982 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_est#13984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
# reuses kernel_1b0c399afa23420994321a1e282349cb

# block kernel 59
# arguments: ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_nnz_count#13980 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D, ##active#13922_nnz_count#13980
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
    Finch.@finch_kernel function kernel_3d549422fdc14d7e8a4a9bf7a914dd55_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_3d549422fdc14d7e8a4a9bf7a914dd55(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_3d549422fdc14d7e8a4a9bf7a914dd55_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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
# arguments: ##active#13922_stored#13985 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_size#13986 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13922_to_sparse#13987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_to_sparse#13987, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
# reuses kernel_d4a3550abd3944a88ead8a127b24e24d

# block kernel 61
# arguments: #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
# reuses kernel_890615be8c8a4b4696fa7b2fe4e9907b

# block kernel 62
# arguments: ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_a9fab314b5884589b861d04df131bfe6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_a9fab314b5884589b861d04df131bfe6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_a9fab314b5884589b861d04df131bfe6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: ##active#13922_use_dense#13981 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_in_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_in_dense#13979, ##active#13922_use_dense#13981, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_ef5871c9c1b84503be113cc433211c3b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_ef5871c9c1b84503be113cc433211c3b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_ef5871c9c1b84503be113cc433211c3b_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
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
# arguments: #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13922_in_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13933 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_in_dense#13979, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #changed#13933, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_c9532a04981b40c99d2a73b2e56a187e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_c9532a04981b40c99d2a73b2e56a187e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_c9532a04981b40c99d2a73b2e56a187e_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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
# arguments: ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13891_prev#13921 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_in_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13922 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13933 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_bucket#13891_prev#13921, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_in_dense#13979, #G_H#13896, #G_L#13893, #active#13922, #bucket#13907, #changed#13933, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_252c37a12b014f33a798ebe96c0ff913_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_252c37a12b014f33a798ebe96c0ff913(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_252c37a12b014f33a798ebe96c0ff913_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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
# arguments: ##active#13922_in_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13922_in_alt#13988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_dense#13991, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, ##active#13922_in_alt#13988, #G_H#13896, #G_L#13893, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_c803f71117c2457ba0be7eaf72c1e300_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_c803f71117c2457ba0be7eaf72c1e300(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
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
    glam_results = kernel_c803f71117c2457ba0be7eaf72c1e300_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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
# arguments: ###D_reached#13911_new#13932_in_dense#13991 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_in_alt#14011 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ###D_reached#13911_new#13932_in_alt#14011, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D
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
    Finch.@finch_kernel function kernel_22f94cae9f0a41e781dd18666280c466_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_22f94cae9f0a41e781dd18666280c466(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_22f94cae9f0a41e781dd18666280c466_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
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
# arguments: ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13911_new#13932_nnz_count#13992 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13911_new#13932_alt#13989, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #bucket#13907, #delta#13889, #hi#13910, #lo#13909, #start#13890, D, ###D_reached#13911_new#13932_nnz_count#13992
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
    Finch.@finch_kernel function kernel_db1922483076423d9d41096d2722ef7b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

function kernel_db1922483076423d9d41096d2722ef7b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_db1922483076423d9d41096d2722ef7b_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13910 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13896 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13907 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13890 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13911_new#13932_alt#13989 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13911_new#13932 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13893_stored#13997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13893_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13922_alt#13977 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13893 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13891 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13913 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13908 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13915 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13911_new#13932_alt#13989, ##D_reached#13911_new#13932, ##G_L#13893_stored#13997, ##G_L#13893_stored#14006, ##active#13922_alt#13977, #G_H#13896, #G_L#13893, #bucket#13907, #condition#13915, #delta#13889, #start#13890, D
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
    Finch.@finch_kernel function kernel_917ad7eca7e24beebc3e8131a9460675_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_917ad7eca7e24beebc3e8131a9460675(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_917ad7eca7e24beebc3e8131a9460675_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13926_nnz_count#14015 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#13925, #active#13926, D, D_new, G, ##active#13926_nnz_count#14015
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = 1
    Finch.@finch_kernel function kernel_c66c0378a67344649a3c51b45f69de77_scalars(v0,v1,v2,v3,v4,v5,v6)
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

function kernel_c66c0378a67344649a3c51b45f69de77(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_c66c0378a67344649a3c51b45f69de77_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 71
# arguments: #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#13937, #D_prev#13925, #active#13926, #changed#13938, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9da2961818c442129b1e88131104bb2f_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_9da2961818c442129b1e88131104bb2f(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_9da2961818c442129b1e88131104bb2f_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 72
# arguments: ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13938 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_in_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13926_alt#14012, ##active#13926_in_dense#14014, #D_new_new#13937, #D_prev#13925, #active#13926, #changed#13938, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_af22e2e12f6441e5be1a1f53818f8e41_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_af22e2e12f6441e5be1a1f53818f8e41(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_af22e2e12f6441e5be1a1f53818f8e41_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 73
# arguments: ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_in_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13938 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_in_dense#14014, #D_new_new#13937, #D_prev#13925, #active#13926, #changed#13938, D, G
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
    Finch.@finch_kernel function kernel_d775da8e6bf14bb7a271f006b00b8e8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_d775da8e6bf14bb7a271f006b00b8e8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_d775da8e6bf14bb7a271f006b00b8e8c_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 74
# arguments: ##active#13926_stored#14031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#14032 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13937_size#14030 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_est#14034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13937_use_dense#14029 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_use_dense#14029, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_4c68e2e2f7084ca08e17dceb02b55a67_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

function kernel_4c68e2e2f7084ca08e17dceb02b55a67(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_4c68e2e2f7084ca08e17dceb02b55a67_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_nnz_count#14028 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13937_alt#14025, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G, ##D_new_new#13937_nnz_count#14028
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
    Finch.@finch_kernel function kernel_35055635c23647ce956052665d4ebd77_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_35055635c23647ce956052665d4ebd77(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_35055635c23647ce956052665d4ebd77_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 76
# arguments: ##D_new_new#13937_stored#14035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13937_size#14036 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_use_dense#14029 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13937_to_sparse#14037 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_to_sparse#14037, ##D_new_new#13937_use_dense#14029, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_99576399e09642b18d3adb54ce942cb7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_99576399e09642b18d3adb54ce942cb7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_99576399e09642b18d3adb54ce942cb7_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 77
# arguments: #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_use_dense#14029 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_use_dense#14029, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_41e2fce8d2af49fbad3b539a47db59ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_41e2fce8d2af49fbad3b539a47db59ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_41e2fce8d2af49fbad3b539a47db59ce_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 78
# arguments: #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_use_dense#14029 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_use_dense#14029, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_b3ec314e4d974dacb50ba27306486f7e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_b3ec314e4d974dacb50ba27306486f7e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_b3ec314e4d974dacb50ba27306486f7e_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 79
# arguments: ##D_new_new#13937_use_dense#14029 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_878e561626df4f989d4df1843c005167_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_878e561626df4f989d4df1843c005167(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_878e561626df4f989d4df1843c005167_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 80
# arguments: ###active#13926_alt#14012_stored#14040 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#14041 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13937_size#14039 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_est#14043 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13937_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_use_dense#14038, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_521c07e36730448181fb7dbb4ef4f61e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

function kernel_521c07e36730448181fb7dbb4ef4f61e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_521c07e36730448181fb7dbb4ef4f61e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_nnz_count#14028 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13937_alt#14025, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G, ##D_new_new#13937_nnz_count#14028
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
    Finch.@finch_kernel function kernel_c5d36496490142d8a19f4edb0e8c8af0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_c5d36496490142d8a19f4edb0e8c8af0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_c5d36496490142d8a19f4edb0e8c8af0_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 82
# arguments: ##D_new_new#13937_stored#14044 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13937_size#14045 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13937_to_sparse#14046 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_to_sparse#14046, ##D_new_new#13937_use_dense#14038, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
# reuses kernel_99576399e09642b18d3adb54ce942cb7

# block kernel 83
# arguments: #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_use_dense#14038, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
# reuses kernel_41e2fce8d2af49fbad3b539a47db59ce

# block kernel 84
# arguments: ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_use_dense#14038, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_f2cc6015e09c4c88a8b3d87edb7f0a9d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_f2cc6015e09c4c88a8b3d87edb7f0a9d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_f2cc6015e09c4c88a8b3d87edb7f0a9d_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 85
# arguments: ##D_new_new#13937_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
# reuses kernel_878e561626df4f989d4df1843c005167

# block kernel 86
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_ea0d70c35a5f4abda974c64f1cb07286_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_ea0d70c35a5f4abda974c64f1cb07286(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_ea0d70c35a5f4abda974c64f1cb07286_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 87
# arguments: #D_stored#14018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13937_stored#14019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13926_size#14017 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_est#14020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_e15166cd3970485388941d326e5444a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_e15166cd3970485388941d326e5444a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_e15166cd3970485388941d326e5444a3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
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
# arguments: #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13926_nnz_count#14015 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G, ##active#13926_nnz_count#14015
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
    Finch.@finch_kernel function kernel_5c05a365c7ce463eb649a4de32f2f2ae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_5c05a365c7ce463eb649a4de32f2f2ae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5c05a365c7ce463eb649a4de32f2f2ae_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 89
# arguments: ##active#13926_stored#14021 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13926_size#14022 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_to_sparse#14023 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_to_sparse#14023, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_e2975d914b7744f9a41cafe513de9a76_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_e2975d914b7744f9a41cafe513de9a76(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_e2975d914b7744f9a41cafe513de9a76_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_f4ba2b8f26e943beb2a3b02529c24f77_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_f4ba2b8f26e943beb2a3b02529c24f77(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_f4ba2b8f26e943beb2a3b02529c24f77_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 91
# arguments: #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_696a6db30b4b43d1abd1587e9bcfa6d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_696a6db30b4b43d1abd1587e9bcfa6d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_696a6db30b4b43d1abd1587e9bcfa6d7_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_4571e58cdc9d4a89bee4766a28cb9b75_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_4571e58cdc9d4a89bee4766a28cb9b75(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_4571e58cdc9d4a89bee4766a28cb9b75_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: #D_stored#14018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13937_stored#14019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13926_size#14017 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_est#14020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
# reuses kernel_e15166cd3970485388941d326e5444a3

# block kernel 94
# arguments: ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13926_nnz_count#14015 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G, ##active#13926_nnz_count#14015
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
    Finch.@finch_kernel function kernel_8fe84a7fb4b3485ea8a2f538aaf080b5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_8fe84a7fb4b3485ea8a2f538aaf080b5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_8fe84a7fb4b3485ea8a2f538aaf080b5_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 95
# arguments: ##active#13926_stored#14021 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13926_size#14022 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_to_sparse#14023 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_to_sparse#14023, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
# reuses kernel_e2975d914b7744f9a41cafe513de9a76

# block kernel 96
# arguments: #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
# reuses kernel_f4ba2b8f26e943beb2a3b02529c24f77

# block kernel 97
# arguments: ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_9307198a2c994de2815f5bcae5611aaf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_9307198a2c994de2815f5bcae5611aaf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_9307198a2c994de2815f5bcae5611aaf_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 98
# arguments: ##active#13926_use_dense#14016 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13926_in_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_in_dense#14014, ##active#13926_use_dense#14016, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, D, G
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
    Finch.@finch_kernel function kernel_3dceda4522684854b6fec3c7eed73efd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3dceda4522684854b6fec3c7eed73efd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3dceda4522684854b6fec3c7eed73efd_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13926_in_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_in_dense#14014, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, #changed#13938, D, G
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
    Finch.@finch_kernel function kernel_a0c86aa1cfd64c2486cdcb458433d242_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_a0c86aa1cfd64c2486cdcb458433d242(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_a0c86aa1cfd64c2486cdcb458433d242_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 100
# arguments: ##active#13926_alt#14012 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13925 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_alt#14025 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13926_in_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13937 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#14033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13926 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_alt#14025, ##D_new_new#13937_in_dense#14027, ##active#13926_alt#14012, ##active#13926_in_dense#14014, #D_new_new#13937, #D_prev#13925, #G_stored#14033, #G_stored#14042, #active#13926, #changed#13938, D, G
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
    Finch.@finch_kernel function kernel_75c78c709fc94cdfb56f3d84508fb1a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_75c78c709fc94cdfb56f3d84508fb1a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_75c78c709fc94cdfb56f3d84508fb1a9_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 101
# arguments: ##active#13926_in_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13926_in_alt#14024 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_in_dense#14027, ##active#13926_in_alt#14024, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_47018474b480470796f243ae82da8b0e_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_47018474b480470796f243ae82da8b0e(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_47018474b480470796f243ae82da8b0e_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 102
# arguments: ##D_new_new#13937_in_dense#14027 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13937_in_alt#14047 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13937_in_alt#14047, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d7773d2bf98747289eb64dad3008eb81_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_d7773d2bf98747289eb64dad3008eb81(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_d7773d2bf98747289eb64dad3008eb81_scalars(glam_s_v0, v1, glam_s_v2)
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
    local nG0, D, D_new, _ok_13917, _condition_13918, _delta_13889, _start_13890, _init_arg_13892, _D_bucket_13891, _ok_13899, _condition_13916, _D_reached_13904, _bucket_13900, _remaining_13901, _condition_13906, _init_arg_13929, _active_13920, __active_13920_nnz_count_13945, _init_arg_13931, __D_reached_13904_new_13927, ___D_reached_13904_new_13927_nnz_count_13957, _init_arg_13943, __active_13920_alt_13942, _init_arg_13955, ___D_reached_13904_new_13927_alt_13954, _G_stored_13962, _G_stored_13971, _lo_13902, _hi_13903, __D_bucket_13891_prev_13919, _changed_13928, __active_13920_in_dense_13944, ___D_reached_13904_new_13927_in_dense_13956, ___D_reached_13904_new_13927_size_13959, __active_13920_stored_13960, _G_size_13961, ___D_reached_13904_new_13927_est_13963, ___D_reached_13904_new_13927_use_dense_13958, ___D_reached_13904_new_13927_stored_13964, ___D_reached_13904_new_13927_size_13965, ___D_reached_13904_new_13927_to_sparse_13966, ___D_reached_13904_new_13927_size_13968, ___active_13920_alt_13942_stored_13969, _G_size_13970, ___D_reached_13904_new_13927_est_13972, ___D_reached_13904_new_13927_use_dense_13967, ___D_reached_13904_new_13927_stored_13973, ___D_reached_13904_new_13927_size_13974, ___D_reached_13904_new_13927_to_sparse_13975, __active_13920_size_13947, ___D_reached_13904_new_13927_stored_13948, __active_13920_est_13949, __active_13920_use_dense_13946, __active_13920_stored_13950, __active_13920_size_13951, __active_13920_to_sparse_13952, __active_13920_in_alt_13953, ___D_reached_13904_new_13927_in_alt_13976, _G_L_13893, _G_H_13896, _D_reached_13911, _bucket_13907, _remaining_13908, _condition_13915, _init_arg_13934, _active_13922, __active_13922_nnz_count_13980, _init_arg_13936, __D_reached_13911_new_13932, ___D_reached_13911_new_13932_nnz_count_13992, _init_arg_13978, __active_13922_alt_13977, _init_arg_13990, ___D_reached_13911_new_13932_alt_13989, __G_L_13893_stored_13997, __G_L_13893_stored_14006, _lo_13909, _hi_13910, __D_bucket_13891_prev_13921, _changed_13933, __active_13922_in_dense_13979, ___D_reached_13911_new_13932_in_dense_13991, ___D_reached_13911_new_13932_size_13994, __active_13922_stored_13995, __G_L_13893_size_13996, ___D_reached_13911_new_13932_est_13998, ___D_reached_13911_new_13932_use_dense_13993, ___D_reached_13911_new_13932_stored_13999, ___D_reached_13911_new_13932_size_14000, ___D_reached_13911_new_13932_to_sparse_14001, ___D_reached_13911_new_13932_size_14003, ___active_13922_alt_13977_stored_14004, __G_L_13893_size_14005, ___D_reached_13911_new_13932_est_14007, ___D_reached_13911_new_13932_use_dense_14002, ___D_reached_13911_new_13932_stored_14008, ___D_reached_13911_new_13932_size_14009, ___D_reached_13911_new_13932_to_sparse_14010, __active_13922_size_13982, ___D_reached_13911_new_13932_stored_13983, __active_13922_est_13984, __active_13922_use_dense_13981, __active_13922_stored_13985, __active_13922_size_13986, __active_13922_to_sparse_13987, __active_13922_in_alt_13988, ___D_reached_13911_new_13932_in_alt_14011, _D_reached_heavy_13913, _active_13926, _D_prev_13925, __active_13926_nnz_count_14015, _init_arg_13941, _D_new_new_13937, __D_new_new_13937_nnz_count_14028, _changed_13938, _init_arg_14013, __active_13926_alt_14012, __active_13926_in_dense_14014, _init_arg_14026, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, _G_stored_14033, _G_stored_14042, __D_new_new_13937_size_14030, __active_13926_stored_14031, _G_size_14032, __D_new_new_13937_est_14034, __D_new_new_13937_use_dense_14029, __D_new_new_13937_stored_14035, __D_new_new_13937_size_14036, __D_new_new_13937_to_sparse_14037, __D_new_new_13937_size_14039, ___active_13926_alt_14012_stored_14040, _G_size_14041, __D_new_new_13937_est_14043, __D_new_new_13937_use_dense_14038, __D_new_new_13937_stored_14044, __D_new_new_13937_size_14045, __D_new_new_13937_to_sparse_14046, __active_13926_size_14017, _D_stored_14018, __D_new_new_13937_stored_14019, __active_13926_est_14020, __active_13926_use_dense_14016, __active_13926_stored_14021, __active_13926_size_14022, __active_13926_to_sparse_14023, __active_13926_in_alt_14024, __D_new_new_13937_in_alt_14047
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13917 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13918 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_13918, D, D_new, G, ) = kernel_84d6c851ba53401ba1fe63b81555893c(D, source, G, D_new, _ok_13917, _condition_13918, finch_size(G, 0), finch_size(G, 1))
    _ok_13917 = glam_release!(_ok_13917, glam_args)
    if _condition_13918[]
        _condition_13918 = glam_release!(_condition_13918, glam_args)
        _delta_13889 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13890 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_delta_13889, _start_13890, D, G, ) = kernel_e8bdaf6e9d19406eb3b1cafa7db11477(D, G, _delta_13889, _start_13890, finch_size(D, 0))
        D_new = glam_release!(D_new, glam_args)
        _init_arg_13892 = glam_size(D, 0)
        _D_bucket_13891 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13892[]))), Int(_init_arg_13892[])))
        _ok_13899 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13916 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_bucket_13891, _condition_13916, _delta_13889, _init_arg_13892, _start_13890, D, G, ) = kernel_9d96930d471b43d1a882a90fc1338125(G, _delta_13889, _D_bucket_13891, _init_arg_13892, _start_13890, D, _ok_13899, _condition_13916, finch_size(G, 0), finch_size(G, 1))
        _ok_13899 = glam_release!(_ok_13899, glam_args)
        if _condition_13916[]
            _condition_13916 = glam_release!(_condition_13916, glam_args)
            _D_reached_13904 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13892[]))), Int(_init_arg_13892[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13892[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13892 = glam_release!(_init_arg_13892, glam_args)
            _bucket_13900 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13901 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13906 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13891, _D_reached_13904, _bucket_13900, _condition_13906, _delta_13889, _start_13890, D, G, ) = kernel_bae38b4a86d34e6085c4faa6bb3cdb95(_D_bucket_13891, _D_reached_13904, _delta_13889, _start_13890, D, G, _bucket_13900, _remaining_13901, _condition_13906)
            _remaining_13901 = glam_release!(_remaining_13901, glam_args)
            _init_arg_13929 = glam_size(_D_bucket_13891, 0)
            _D_bucket_13891 = glam_release!(_D_bucket_13891, glam_args)
            _active_13920 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13929[]))), Int(_init_arg_13929[])))
            _init_arg_13929 = glam_release!(_init_arg_13929, glam_args)
            __active_13920_nnz_count_13945 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13920_nnz_count_13945 = glam_release!(__active_13920_nnz_count_13945, glam_args)
            _init_arg_13931 = glam_size(_D_reached_13904, 0)
            _D_reached_13904 = glam_release!(_D_reached_13904, glam_args)
            __D_reached_13904_new_13927 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13931[]))), Int(_init_arg_13931[])))
            _init_arg_13931 = glam_release!(_init_arg_13931, glam_args)
            ___D_reached_13904_new_13927_nnz_count_13957 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_13943 = glam_size(_active_13920, 0)
            _active_13920 = glam_release!(_active_13920, glam_args)
            __active_13920_alt_13942 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13943[]))), Int(_init_arg_13943[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13943[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13943 = glam_release!(_init_arg_13943, glam_args)
            _init_arg_13955 = glam_size(__D_reached_13904_new_13927, 0)
            ___D_reached_13904_new_13927_alt_13954 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13955[]))), Int(_init_arg_13955[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13955[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13955 = glam_release!(_init_arg_13955, glam_args)
            _G_stored_13962 = glam_dimension_size(G, 1)
            _G_stored_13971 = glam_dimension_size(G, 1)
            while _condition_13906[]
                _condition_13906 = glam_release!(_condition_13906, glam_args)
                _lo_13902 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_13920 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13891_prev_13919 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_13928 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13920_in_dense_13944 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_13904_new_13927_in_dense_13956 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13920_nnz_count_13945 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_in_dense_13944, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _changed_13928, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_nnz_count_13945, ) = kernel_b7ce50b547f44b718f20372e80b2fa74(_start_13890, _bucket_13900, _delta_13889, D, ___D_reached_13904_new_13927_alt_13954, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, G, _lo_13902, _hi_13903, _active_13920, __D_bucket_13891_prev_13919, _changed_13928, __active_13920_in_dense_13944, ___D_reached_13904_new_13927_in_dense_13956, __active_13920_nnz_count_13945, finch_size(D, 0))
                while _changed_13928[]
                    _changed_13928 = glam_release!(_changed_13928, glam_args)
                    ___D_reached_13904_new_13927_in_dense_13956 = glam_release!(___D_reached_13904_new_13927_in_dense_13956, glam_args)
                    if __active_13920_in_dense_13944[]
                        __active_13920_in_dense_13944 = glam_release!(__active_13920_in_dense_13944, glam_args)
                        ___D_reached_13904_new_13927_size_13959 = glam_size(__D_reached_13904_new_13927, 0)
                        __active_13920_stored_13960 = glam_nnz(_active_13920, __active_13920_nnz_count_13945, 0)
                        _G_size_13961 = glam_size(G, 0)
                        ___D_reached_13904_new_13927_est_13963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13904_new_13927_use_dense_13958 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_use_dense_13958, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_ed169e7fc7a94ca4bdee7d8da00dfd07(__active_13920_stored_13960, _G_size_13961, _G_stored_13962, ___D_reached_13904_new_13927_size_13959, ___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_est_13963, ___D_reached_13904_new_13927_use_dense_13958)
                        ___D_reached_13904_new_13927_est_13963 = glam_release!(___D_reached_13904_new_13927_est_13963, glam_args)
                        ___D_reached_13904_new_13927_size_13959 = glam_release!(___D_reached_13904_new_13927_size_13959, glam_args)
                        __active_13920_stored_13960 = glam_release!(__active_13920_stored_13960, glam_args)
                        _G_size_13961 = glam_release!(_G_size_13961, glam_args)
                        if ___D_reached_13904_new_13927_use_dense_13958[]
                            ___D_reached_13904_new_13927_nnz_count_13957 = glam_release!(___D_reached_13904_new_13927_nnz_count_13957, glam_args)
                            __D_reached_13904_new_13927 = glam_release!(__D_reached_13904_new_13927, glam_args)
                            __D_reached_13904_new_13927 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_13904_new_13927_nnz_count_13957 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_nnz_count_13957, ) = kernel_33c9cddb4a9a401c860b235d79db740d(_active_13920, G, ___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, __D_reached_13904_new_13927, ___D_reached_13904_new_13927_nnz_count_13957, finch_size(_active_13920, 0), finch_size(G, 1))
                            ___D_reached_13904_new_13927_use_dense_13958 = glam_release!(___D_reached_13904_new_13927_use_dense_13958, glam_args)
                            ___D_reached_13904_new_13927_stored_13964 = glam_nnz(__D_reached_13904_new_13927, ___D_reached_13904_new_13927_nnz_count_13957, 0)
                            ___D_reached_13904_new_13927_size_13965 = glam_size(__D_reached_13904_new_13927, 0)
                            ___D_reached_13904_new_13927_use_dense_13958 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13904_new_13927_to_sparse_13966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_to_sparse_13966, ___D_reached_13904_new_13927_use_dense_13958, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_627ac8c30461411c9f5cfaf9ef9ef6f9(___D_reached_13904_new_13927_stored_13964, ___D_reached_13904_new_13927_size_13965, ___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_use_dense_13958, ___D_reached_13904_new_13927_to_sparse_13966)
                            ___D_reached_13904_new_13927_size_13965 = glam_release!(___D_reached_13904_new_13927_size_13965, glam_args)
                            ___D_reached_13904_new_13927_stored_13964 = glam_release!(___D_reached_13904_new_13927_stored_13964, glam_args)
                            if ___D_reached_13904_new_13927_to_sparse_13966[]
                                ___D_reached_13904_new_13927_to_sparse_13966 = glam_release!(___D_reached_13904_new_13927_to_sparse_13966, glam_args)
                                ___D_reached_13904_new_13927_alt_13954 = glam_release!(___D_reached_13904_new_13927_alt_13954, glam_args)
                                ___D_reached_13904_new_13927_alt_13954 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13904_new_13927, 0), ))
                                (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_use_dense_13958, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_9bb4fcb38c3946b1bd559b90243ffafe(__D_reached_13904_new_13927, ___D_reached_13904_new_13927_use_dense_13958, __D_bucket_13891_prev_13919, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_alt_13954, finch_size(__D_reached_13904_new_13927, 0))
                            else
                                ___D_reached_13904_new_13927_to_sparse_13966 = glam_release!(___D_reached_13904_new_13927_to_sparse_13966, glam_args)
                            end
                        else
                            ___D_reached_13904_new_13927_alt_13954 = glam_release!(___D_reached_13904_new_13927_alt_13954, glam_args)
                            ___D_reached_13904_new_13927_alt_13954 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_use_dense_13958, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_19fccf22557342959326e992bbcb65ff(_active_13920, G, ___D_reached_13904_new_13927_use_dense_13958, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, ___D_reached_13904_new_13927_alt_13954, finch_size(_active_13920, 0), finch_size(G, 1))
                        end
                        ___D_reached_13904_new_13927_in_dense_13956 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_8e5052820f8a4a15942483536abbf6fc(___D_reached_13904_new_13927_use_dense_13958, ___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_in_dense_13956)
                        ___D_reached_13904_new_13927_use_dense_13958 = glam_release!(___D_reached_13904_new_13927_use_dense_13958, glam_args)
                    else
                        __active_13920_in_dense_13944 = glam_release!(__active_13920_in_dense_13944, glam_args)
                        ___D_reached_13904_new_13927_size_13968 = glam_size(__D_reached_13904_new_13927, 0)
                        ___active_13920_alt_13942_stored_13969 = glam_dimension_size(__active_13920_alt_13942, 0)
                        _G_size_13970 = glam_size(G, 0)
                        ___D_reached_13904_new_13927_est_13972 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13904_new_13927_use_dense_13967 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_use_dense_13967, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_2712f8e0a6aa46faa2f37d9cef938d1e(___active_13920_alt_13942_stored_13969, _G_size_13970, _G_stored_13971, ___D_reached_13904_new_13927_size_13968, ___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_est_13972, ___D_reached_13904_new_13927_use_dense_13967)
                        ___D_reached_13904_new_13927_est_13972 = glam_release!(___D_reached_13904_new_13927_est_13972, glam_args)
                        ___D_reached_13904_new_13927_size_13968 = glam_release!(___D_reached_13904_new_13927_size_13968, glam_args)
                        ___active_13920_alt_13942_stored_13969 = glam_release!(___active_13920_alt_13942_stored_13969, glam_args)
                        _G_size_13970 = glam_release!(_G_size_13970, glam_args)
                        if ___D_reached_13904_new_13927_use_dense_13967[]
                            ___D_reached_13904_new_13927_nnz_count_13957 = glam_release!(___D_reached_13904_new_13927_nnz_count_13957, glam_args)
                            __D_reached_13904_new_13927 = glam_release!(__D_reached_13904_new_13927, glam_args)
                            __D_reached_13904_new_13927 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_13904_new_13927_nnz_count_13957 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_nnz_count_13957, ) = kernel_6d732b41544a45d7b4478fdf9fa20be5(__active_13920_alt_13942, G, ___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, __D_reached_13904_new_13927, ___D_reached_13904_new_13927_nnz_count_13957, finch_size(__active_13920_alt_13942, 0), finch_size(G, 1))
                            ___D_reached_13904_new_13927_use_dense_13967 = glam_release!(___D_reached_13904_new_13927_use_dense_13967, glam_args)
                            ___D_reached_13904_new_13927_stored_13973 = glam_nnz(__D_reached_13904_new_13927, ___D_reached_13904_new_13927_nnz_count_13957, 0)
                            ___D_reached_13904_new_13927_size_13974 = glam_size(__D_reached_13904_new_13927, 0)
                            ___D_reached_13904_new_13927_use_dense_13967 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13904_new_13927_to_sparse_13975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_to_sparse_13975, ___D_reached_13904_new_13927_use_dense_13967, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_627ac8c30461411c9f5cfaf9ef9ef6f9(___D_reached_13904_new_13927_stored_13973, ___D_reached_13904_new_13927_size_13974, ___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_use_dense_13967, ___D_reached_13904_new_13927_to_sparse_13975)
                            ___D_reached_13904_new_13927_size_13974 = glam_release!(___D_reached_13904_new_13927_size_13974, glam_args)
                            ___D_reached_13904_new_13927_stored_13973 = glam_release!(___D_reached_13904_new_13927_stored_13973, glam_args)
                            if ___D_reached_13904_new_13927_to_sparse_13975[]
                                ___D_reached_13904_new_13927_to_sparse_13975 = glam_release!(___D_reached_13904_new_13927_to_sparse_13975, glam_args)
                                ___D_reached_13904_new_13927_alt_13954 = glam_release!(___D_reached_13904_new_13927_alt_13954, glam_args)
                                ___D_reached_13904_new_13927_alt_13954 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13904_new_13927, 0), ))
                                (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_use_dense_13967, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_9bb4fcb38c3946b1bd559b90243ffafe(__D_reached_13904_new_13927, ___D_reached_13904_new_13927_use_dense_13967, __D_bucket_13891_prev_13919, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_alt_13954, finch_size(__D_reached_13904_new_13927, 0))
                            else
                                ___D_reached_13904_new_13927_to_sparse_13975 = glam_release!(___D_reached_13904_new_13927_to_sparse_13975, glam_args)
                            end
                        else
                            ___D_reached_13904_new_13927_alt_13954 = glam_release!(___D_reached_13904_new_13927_alt_13954, glam_args)
                            ___D_reached_13904_new_13927_alt_13954 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_use_dense_13967, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_21b9f1de388a4bef9c3ba3d5320fc56a(__active_13920_alt_13942, G, ___D_reached_13904_new_13927_use_dense_13967, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, ___D_reached_13904_new_13927_alt_13954, finch_size(__active_13920_alt_13942, 0), finch_size(G, 1))
                        end
                        ___D_reached_13904_new_13927_in_dense_13956 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_8e5052820f8a4a15942483536abbf6fc(___D_reached_13904_new_13927_use_dense_13967, ___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ___D_reached_13904_new_13927_in_dense_13956)
                        ___D_reached_13904_new_13927_use_dense_13967 = glam_release!(___D_reached_13904_new_13927_use_dense_13967, glam_args)
                    end
                    if ___D_reached_13904_new_13927_in_dense_13956[]
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_702efa2b060343cf811ea198560aff47(D, __D_reached_13904_new_13927, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, G, finch_size(D, 0))
                        __active_13920_size_13947 = glam_size(_active_13920, 0)
                        ___D_reached_13904_new_13927_stored_13948 = glam_nnz(__D_reached_13904_new_13927, ___D_reached_13904_new_13927_nnz_count_13957, 0)
                        __active_13920_est_13949 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13920_use_dense_13946 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_b9626c98bcfa42518418a36e8b7fbee3(___D_reached_13904_new_13927_stored_13948, __active_13920_size_13947, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_est_13949, __active_13920_use_dense_13946)
                        ___D_reached_13904_new_13927_stored_13948 = glam_release!(___D_reached_13904_new_13927_stored_13948, glam_args)
                        __active_13920_est_13949 = glam_release!(__active_13920_est_13949, glam_args)
                        __active_13920_size_13947 = glam_release!(__active_13920_size_13947, glam_args)
                        if __active_13920_use_dense_13946[]
                            __active_13920_nnz_count_13945 = glam_release!(__active_13920_nnz_count_13945, glam_args)
                            _active_13920 = glam_release!(_active_13920, glam_args)
                            _active_13920 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13904_new_13927, 0), ))
                            __active_13920_nnz_count_13945 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_nnz_count_13945, ) = kernel_3f620b87bedc416690a4d0bb3c1a6d9f(__D_reached_13904_new_13927, __D_bucket_13891_prev_13919, D, _lo_13902, _hi_13903, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, G, _active_13920, __active_13920_nnz_count_13945, finch_size(__D_reached_13904_new_13927, 0))
                            __active_13920_use_dense_13946 = glam_release!(__active_13920_use_dense_13946, glam_args)
                            __active_13920_stored_13950 = glam_nnz(_active_13920, __active_13920_nnz_count_13945, 0)
                            __active_13920_size_13951 = glam_size(_active_13920, 0)
                            __active_13920_use_dense_13946 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13920_to_sparse_13952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_to_sparse_13952, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_5d5f4129868b4bec90f09ecc64a28b3b(__active_13920_stored_13950, __active_13920_size_13951, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_use_dense_13946, __active_13920_to_sparse_13952)
                            __active_13920_size_13951 = glam_release!(__active_13920_size_13951, glam_args)
                            __active_13920_stored_13950 = glam_release!(__active_13920_stored_13950, glam_args)
                            if __active_13920_to_sparse_13952[]
                                __active_13920_to_sparse_13952 = glam_release!(__active_13920_to_sparse_13952, glam_args)
                                __active_13920_alt_13942 = glam_release!(__active_13920_alt_13942, glam_args)
                                __active_13920_alt_13942 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13920, 0), ))
                                (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_cd66f2438f4f4cefae97feb84bf11790(_active_13920, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_alt_13942, finch_size(_active_13920, 0))
                            else
                                __active_13920_to_sparse_13952 = glam_release!(__active_13920_to_sparse_13952, glam_args)
                            end
                        else
                            __active_13920_alt_13942 = glam_release!(__active_13920_alt_13942, glam_args)
                            __active_13920_alt_13942 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13904_new_13927, 0), ))
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_d34f8b9215e240eab76af617d35c3449(__D_reached_13904_new_13927, __D_bucket_13891_prev_13919, D, _lo_13902, _hi_13903, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _start_13890, G, __active_13920_alt_13942, finch_size(__D_reached_13904_new_13927, 0))
                        end
                    else
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_141f500bd1e4418ebd4f71e6e633b0d7(D, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, G, finch_size(D, 0))
                        __active_13920_size_13947 = glam_size(_active_13920, 0)
                        ___D_reached_13904_new_13927_stored_13948 = glam_dimension_size(___D_reached_13904_new_13927_alt_13954, 0)
                        __active_13920_est_13949 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13920_use_dense_13946 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_b9626c98bcfa42518418a36e8b7fbee3(___D_reached_13904_new_13927_stored_13948, __active_13920_size_13947, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_est_13949, __active_13920_use_dense_13946)
                        ___D_reached_13904_new_13927_stored_13948 = glam_release!(___D_reached_13904_new_13927_stored_13948, glam_args)
                        __active_13920_est_13949 = glam_release!(__active_13920_est_13949, glam_args)
                        __active_13920_size_13947 = glam_release!(__active_13920_size_13947, glam_args)
                        if __active_13920_use_dense_13946[]
                            __active_13920_nnz_count_13945 = glam_release!(__active_13920_nnz_count_13945, glam_args)
                            _active_13920 = glam_release!(_active_13920, glam_args)
                            _active_13920 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13904_new_13927_alt_13954, 0), ))
                            __active_13920_nnz_count_13945 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_nnz_count_13945, ) = kernel_04d690d5cd754b62bfe40a8ce91fedd6(___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, D, _lo_13902, _hi_13903, ___D_reached_13904_new_13927_in_dense_13956, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, G, _active_13920, __active_13920_nnz_count_13945, finch_size(___D_reached_13904_new_13927_alt_13954, 0))
                            __active_13920_use_dense_13946 = glam_release!(__active_13920_use_dense_13946, glam_args)
                            __active_13920_stored_13950 = glam_nnz(_active_13920, __active_13920_nnz_count_13945, 0)
                            __active_13920_size_13951 = glam_size(_active_13920, 0)
                            __active_13920_use_dense_13946 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13920_to_sparse_13952 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_to_sparse_13952, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_5d5f4129868b4bec90f09ecc64a28b3b(__active_13920_stored_13950, __active_13920_size_13951, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_use_dense_13946, __active_13920_to_sparse_13952)
                            __active_13920_size_13951 = glam_release!(__active_13920_size_13951, glam_args)
                            __active_13920_stored_13950 = glam_release!(__active_13920_stored_13950, glam_args)
                            if __active_13920_to_sparse_13952[]
                                __active_13920_to_sparse_13952 = glam_release!(__active_13920_to_sparse_13952, glam_args)
                                __active_13920_alt_13942 = glam_release!(__active_13920_alt_13942, glam_args)
                                __active_13920_alt_13942 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13920, 0), ))
                                (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_cd66f2438f4f4cefae97feb84bf11790(_active_13920, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_alt_13942, finch_size(_active_13920, 0))
                            else
                                __active_13920_to_sparse_13952 = glam_release!(__active_13920_to_sparse_13952, glam_args)
                            end
                        else
                            __active_13920_alt_13942 = glam_release!(__active_13920_alt_13942, glam_args)
                            __active_13920_alt_13942 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_13904_new_13927_alt_13954, 0), ))
                            (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_bd6f8a04925f49cab8c5a90bfbf3bc3a(___D_reached_13904_new_13927_alt_13954, __D_bucket_13891_prev_13919, D, _lo_13902, _hi_13903, ___D_reached_13904_new_13927_in_dense_13956, __D_reached_13904_new_13927, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _start_13890, G, __active_13920_alt_13942, finch_size(___D_reached_13904_new_13927_alt_13954, 0))
                        end
                    end
                    __active_13920_in_dense_13944 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_in_dense_13944, __active_13920_use_dense_13946, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_5e35e19fb6d24171a640f16e5a9c8212(__active_13920_use_dense_13946, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, __active_13920_in_dense_13944)
                    if __active_13920_use_dense_13946[]
                        __active_13920_use_dense_13946 = glam_release!(__active_13920_use_dense_13946, glam_args)
                        _changed_13928 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_in_dense_13944, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _changed_13928, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_e53b7538df6743a3a90a64c30d7fa217(_active_13920, D, _lo_13902, _hi_13903, __D_bucket_13891_prev_13919, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_in_dense_13944, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, G, _changed_13928, finch_size(_active_13920, 0))
                    else
                        __active_13920_use_dense_13946 = glam_release!(__active_13920_use_dense_13946, glam_args)
                        _changed_13928 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_bucket_13891_prev_13919, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_in_dense_13944, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _changed_13928, _delta_13889, _hi_13903, _lo_13902, _start_13890, D, G, ) = kernel_67027ca8d15a49feb48bb14fb2fe5682(__active_13920_alt_13942, D, _lo_13902, _hi_13903, __D_bucket_13891_prev_13919, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_reached_13904_new_13927, __active_13920_in_dense_13944, _G_stored_13962, _G_stored_13971, _active_13920, _bucket_13900, _delta_13889, _start_13890, G, _changed_13928, finch_size(__active_13920_alt_13942, 0))
                    end
                end
                _changed_13928 = glam_release!(_changed_13928, glam_args)
                __active_13920_in_alt_13953 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_reached_13904_new_13927, __active_13920_alt_13942, __active_13920_in_alt_13953, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, D, G, ) = kernel_7b38fc1a16a848c0b7e75271b8208b91(__active_13920_in_dense_13944, ___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_dense_13956, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, D, G, __active_13920_in_alt_13953)
                __D_bucket_13891_prev_13919 = glam_release!(__D_bucket_13891_prev_13919, glam_args)
                __active_13920_in_dense_13944 = glam_release!(__active_13920_in_dense_13944, glam_args)
                __active_13920_nnz_count_13945 = glam_release!(__active_13920_nnz_count_13945, glam_args)
                _active_13920 = glam_release!(_active_13920, glam_args)
                _hi_13903 = glam_release!(_hi_13903, glam_args)
                _lo_13902 = glam_release!(_lo_13902, glam_args)
                if __active_13920_in_alt_13953[]
                    __active_13920_in_alt_13953 = glam_release!(__active_13920_in_alt_13953, glam_args)
                else
                    __active_13920_in_alt_13953 = glam_release!(__active_13920_in_alt_13953, glam_args)
                end
                ___D_reached_13904_new_13927_in_alt_13976 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13904_new_13927_alt_13954, ___D_reached_13904_new_13927_in_alt_13976, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, D, G, ) = kernel_fee69cc27c4441c28d686cb50ee46dd0(___D_reached_13904_new_13927_in_dense_13956, ___D_reached_13904_new_13927_alt_13954, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, D, G, ___D_reached_13904_new_13927_in_alt_13976)
                ___D_reached_13904_new_13927_in_dense_13956 = glam_release!(___D_reached_13904_new_13927_in_dense_13956, glam_args)
                if ___D_reached_13904_new_13927_in_alt_13976[]
                    ___D_reached_13904_new_13927_in_alt_13976 = glam_release!(___D_reached_13904_new_13927_in_alt_13976, glam_args)
                    ___D_reached_13904_new_13927_nnz_count_13957 = glam_release!(___D_reached_13904_new_13927_nnz_count_13957, glam_args)
                    __D_reached_13904_new_13927 = glam_release!(__D_reached_13904_new_13927, glam_args)
                    __D_reached_13904_new_13927 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13904_new_13927_alt_13954, 0), ))
                    ___D_reached_13904_new_13927_nnz_count_13957 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (___D_reached_13904_new_13927_alt_13954, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, D, G, ___D_reached_13904_new_13927_nnz_count_13957, ) = kernel_df492c51ce4e43d78048c973d0db4f90(___D_reached_13904_new_13927_alt_13954, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _delta_13889, _start_13890, D, G, __D_reached_13904_new_13927, ___D_reached_13904_new_13927_nnz_count_13957, finch_size(___D_reached_13904_new_13927_alt_13954, 0))
                else
                    ___D_reached_13904_new_13927_in_alt_13976 = glam_release!(___D_reached_13904_new_13927_in_alt_13976, glam_args)
                end
                _remaining_13901 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13906 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13904_new_13927_alt_13954, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, _bucket_13900, _condition_13906, _delta_13889, _start_13890, D, G, ) = kernel_dfa6f844a08d48fbb1ab43fe680e1045(_bucket_13900, D, _start_13890, _delta_13889, ___D_reached_13904_new_13927_alt_13954, __D_reached_13904_new_13927, __active_13920_alt_13942, _G_stored_13962, _G_stored_13971, G, _remaining_13901, _condition_13906, finch_size(D, 0))
                _remaining_13901 = glam_release!(_remaining_13901, glam_args)
            end
            _condition_13906 = glam_release!(_condition_13906, glam_args)
            ___D_reached_13904_new_13927_alt_13954 = glam_release!(___D_reached_13904_new_13927_alt_13954, glam_args)
            ___D_reached_13904_new_13927_nnz_count_13957 = glam_release!(___D_reached_13904_new_13927_nnz_count_13957, glam_args)
            __D_reached_13904_new_13927 = glam_release!(__D_reached_13904_new_13927, glam_args)
            __active_13920_alt_13942 = glam_release!(__active_13920_alt_13942, glam_args)
            _G_stored_13962 = glam_release!(_G_stored_13962, glam_args)
            _G_stored_13971 = glam_release!(_G_stored_13971, glam_args)
            _bucket_13900 = glam_release!(_bucket_13900, glam_args)
            _delta_13889 = glam_release!(_delta_13889, glam_args)
            _start_13890 = glam_release!(_start_13890, glam_args)
        else
            _condition_13916 = glam_release!(_condition_13916, glam_args)
            _G_L_13893 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13896 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (_D_bucket_13891, _G_H_13896, _G_L_13893, _delta_13889, _init_arg_13892, _start_13890, D, ) = kernel_35331c4fb0a14bb1bc3300efab4218ac(_delta_13889, G, _D_bucket_13891, _init_arg_13892, _start_13890, D, _G_L_13893, _G_H_13896, finch_size(G, 0), finch_size(G, 1))
            _D_reached_13911 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13892[]))), Int(_init_arg_13892[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13892[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13892 = glam_release!(_init_arg_13892, glam_args)
            _bucket_13907 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13908 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13891, _D_reached_13911, _G_H_13896, _G_L_13893, _bucket_13907, _condition_13915, _delta_13889, _start_13890, D, ) = kernel_8473435fb5ab4d97ae54158db3d2bccd(_D_bucket_13891, _D_reached_13911, _G_H_13896, _G_L_13893, _delta_13889, _start_13890, D, _bucket_13907, _remaining_13908, _condition_13915)
            _remaining_13908 = glam_release!(_remaining_13908, glam_args)
            _init_arg_13934 = glam_size(_D_bucket_13891, 0)
            _D_bucket_13891 = glam_release!(_D_bucket_13891, glam_args)
            _active_13922 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13934[]))), Int(_init_arg_13934[])))
            _init_arg_13934 = glam_release!(_init_arg_13934, glam_args)
            __active_13922_nnz_count_13980 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13922_nnz_count_13980 = glam_release!(__active_13922_nnz_count_13980, glam_args)
            _init_arg_13936 = glam_size(_D_reached_13911, 0)
            _D_reached_13911 = glam_release!(_D_reached_13911, glam_args)
            __D_reached_13911_new_13932 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13936[]))), Int(_init_arg_13936[])))
            _init_arg_13936 = glam_release!(_init_arg_13936, glam_args)
            ___D_reached_13911_new_13932_nnz_count_13992 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_13978 = glam_size(_active_13922, 0)
            _active_13922 = glam_release!(_active_13922, glam_args)
            __active_13922_alt_13977 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13978[]))), Int(_init_arg_13978[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13978[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13978 = glam_release!(_init_arg_13978, glam_args)
            _init_arg_13990 = glam_size(__D_reached_13911_new_13932, 0)
            ___D_reached_13911_new_13932_alt_13989 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13990[]))), Int(_init_arg_13990[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13990[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13990 = glam_release!(_init_arg_13990, glam_args)
            __G_L_13893_stored_13997 = glam_dimension_size(_G_L_13893, 1)
            __G_L_13893_stored_14006 = glam_dimension_size(_G_L_13893, 1)
            while _condition_13915[]
                _condition_13915 = glam_release!(_condition_13915, glam_args)
                _lo_13909 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13910 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_13922 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13891_prev_13921 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_13933 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13922_in_dense_13979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_13911_new_13932_in_dense_13991 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13922_nnz_count_13980 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_in_dense_13979, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _changed_13933, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_nnz_count_13980, ) = kernel_bc70366cb4714431abcf3351d2b6b421(_start_13890, _bucket_13907, _delta_13889, D, ___D_reached_13911_new_13932_alt_13989, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _lo_13909, _hi_13910, _active_13922, __D_bucket_13891_prev_13921, _changed_13933, __active_13922_in_dense_13979, ___D_reached_13911_new_13932_in_dense_13991, __active_13922_nnz_count_13980, finch_size(D, 0))
                while _changed_13933[]
                    _changed_13933 = glam_release!(_changed_13933, glam_args)
                    ___D_reached_13911_new_13932_in_dense_13991 = glam_release!(___D_reached_13911_new_13932_in_dense_13991, glam_args)
                    if __active_13922_in_dense_13979[]
                        __active_13922_in_dense_13979 = glam_release!(__active_13922_in_dense_13979, glam_args)
                        ___D_reached_13911_new_13932_size_13994 = glam_size(__D_reached_13911_new_13932, 0)
                        __active_13922_stored_13995 = glam_nnz(_active_13922, __active_13922_nnz_count_13980, 0)
                        __G_L_13893_size_13996 = glam_size(_G_L_13893, 0)
                        ___D_reached_13911_new_13932_est_13998 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13911_new_13932_use_dense_13993 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_use_dense_13993, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_88478c66c712478188ddd1f8d60939ed(__active_13922_stored_13995, __G_L_13893_size_13996, __G_L_13893_stored_13997, ___D_reached_13911_new_13932_size_13994, ___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_est_13998, ___D_reached_13911_new_13932_use_dense_13993)
                        ___D_reached_13911_new_13932_est_13998 = glam_release!(___D_reached_13911_new_13932_est_13998, glam_args)
                        ___D_reached_13911_new_13932_size_13994 = glam_release!(___D_reached_13911_new_13932_size_13994, glam_args)
                        __G_L_13893_size_13996 = glam_release!(__G_L_13893_size_13996, glam_args)
                        __active_13922_stored_13995 = glam_release!(__active_13922_stored_13995, glam_args)
                        if ___D_reached_13911_new_13932_use_dense_13993[]
                            ___D_reached_13911_new_13932_nnz_count_13992 = glam_release!(___D_reached_13911_new_13932_nnz_count_13992, glam_args)
                            __D_reached_13911_new_13932 = glam_release!(__D_reached_13911_new_13932, glam_args)
                            __D_reached_13911_new_13932 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13893, 1), ))
                            ___D_reached_13911_new_13932_nnz_count_13992 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_nnz_count_13992, ) = kernel_47c987b874bb4b8fbad3df3f3187133c(_active_13922, _G_L_13893, ___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __D_reached_13911_new_13932, ___D_reached_13911_new_13932_nnz_count_13992, finch_size(_active_13922, 0), finch_size(_G_L_13893, 1))
                            ___D_reached_13911_new_13932_use_dense_13993 = glam_release!(___D_reached_13911_new_13932_use_dense_13993, glam_args)
                            ___D_reached_13911_new_13932_stored_13999 = glam_nnz(__D_reached_13911_new_13932, ___D_reached_13911_new_13932_nnz_count_13992, 0)
                            ___D_reached_13911_new_13932_size_14000 = glam_size(__D_reached_13911_new_13932, 0)
                            ___D_reached_13911_new_13932_use_dense_13993 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13911_new_13932_to_sparse_14001 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_to_sparse_14001, ___D_reached_13911_new_13932_use_dense_13993, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_4a9db4772451490ab3f9716ab54676ca(___D_reached_13911_new_13932_stored_13999, ___D_reached_13911_new_13932_size_14000, ___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_use_dense_13993, ___D_reached_13911_new_13932_to_sparse_14001)
                            ___D_reached_13911_new_13932_size_14000 = glam_release!(___D_reached_13911_new_13932_size_14000, glam_args)
                            ___D_reached_13911_new_13932_stored_13999 = glam_release!(___D_reached_13911_new_13932_stored_13999, glam_args)
                            if ___D_reached_13911_new_13932_to_sparse_14001[]
                                ___D_reached_13911_new_13932_to_sparse_14001 = glam_release!(___D_reached_13911_new_13932_to_sparse_14001, glam_args)
                                ___D_reached_13911_new_13932_alt_13989 = glam_release!(___D_reached_13911_new_13932_alt_13989, glam_args)
                                ___D_reached_13911_new_13932_alt_13989 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13911_new_13932, 0), ))
                                (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_use_dense_13993, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_d19fcb9aedfd4746810492b3fc36f27a(__D_reached_13911_new_13932, ___D_reached_13911_new_13932_use_dense_13993, __D_bucket_13891_prev_13921, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_alt_13989, finch_size(__D_reached_13911_new_13932, 0))
                            else
                                ___D_reached_13911_new_13932_to_sparse_14001 = glam_release!(___D_reached_13911_new_13932_to_sparse_14001, glam_args)
                            end
                        else
                            ___D_reached_13911_new_13932_alt_13989 = glam_release!(___D_reached_13911_new_13932_alt_13989, glam_args)
                            ___D_reached_13911_new_13932_alt_13989 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13893, 1), ))
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_use_dense_13993, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_7160a43a3dbb43a693d88ee542f58717(_active_13922, _G_L_13893, ___D_reached_13911_new_13932_use_dense_13993, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_alt_13989, finch_size(_active_13922, 0), finch_size(_G_L_13893, 1))
                        end
                        ___D_reached_13911_new_13932_in_dense_13991 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_284781e8c9414805b5900f6c3e31b3e2(___D_reached_13911_new_13932_use_dense_13993, ___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_in_dense_13991)
                        ___D_reached_13911_new_13932_use_dense_13993 = glam_release!(___D_reached_13911_new_13932_use_dense_13993, glam_args)
                    else
                        __active_13922_in_dense_13979 = glam_release!(__active_13922_in_dense_13979, glam_args)
                        ___D_reached_13911_new_13932_size_14003 = glam_size(__D_reached_13911_new_13932, 0)
                        ___active_13922_alt_13977_stored_14004 = glam_dimension_size(__active_13922_alt_13977, 0)
                        __G_L_13893_size_14005 = glam_size(_G_L_13893, 0)
                        ___D_reached_13911_new_13932_est_14007 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13911_new_13932_use_dense_14002 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_use_dense_14002, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_4147e4f6d7a645708a7edeae1c70e230(___active_13922_alt_13977_stored_14004, __G_L_13893_size_14005, __G_L_13893_stored_14006, ___D_reached_13911_new_13932_size_14003, ___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_est_14007, ___D_reached_13911_new_13932_use_dense_14002)
                        ___D_reached_13911_new_13932_est_14007 = glam_release!(___D_reached_13911_new_13932_est_14007, glam_args)
                        ___D_reached_13911_new_13932_size_14003 = glam_release!(___D_reached_13911_new_13932_size_14003, glam_args)
                        ___active_13922_alt_13977_stored_14004 = glam_release!(___active_13922_alt_13977_stored_14004, glam_args)
                        __G_L_13893_size_14005 = glam_release!(__G_L_13893_size_14005, glam_args)
                        if ___D_reached_13911_new_13932_use_dense_14002[]
                            ___D_reached_13911_new_13932_nnz_count_13992 = glam_release!(___D_reached_13911_new_13932_nnz_count_13992, glam_args)
                            __D_reached_13911_new_13932 = glam_release!(__D_reached_13911_new_13932, glam_args)
                            __D_reached_13911_new_13932 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13893, 1), ))
                            ___D_reached_13911_new_13932_nnz_count_13992 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_nnz_count_13992, ) = kernel_17f3c667e0a743efbc3163512c271f3c(__active_13922_alt_13977, _G_L_13893, ___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __G_L_13893_stored_13997, __G_L_13893_stored_14006, _G_H_13896, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __D_reached_13911_new_13932, ___D_reached_13911_new_13932_nnz_count_13992, finch_size(__active_13922_alt_13977, 0), finch_size(_G_L_13893, 1))
                            ___D_reached_13911_new_13932_use_dense_14002 = glam_release!(___D_reached_13911_new_13932_use_dense_14002, glam_args)
                            ___D_reached_13911_new_13932_stored_14008 = glam_nnz(__D_reached_13911_new_13932, ___D_reached_13911_new_13932_nnz_count_13992, 0)
                            ___D_reached_13911_new_13932_size_14009 = glam_size(__D_reached_13911_new_13932, 0)
                            ___D_reached_13911_new_13932_use_dense_14002 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13911_new_13932_to_sparse_14010 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_to_sparse_14010, ___D_reached_13911_new_13932_use_dense_14002, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_4a9db4772451490ab3f9716ab54676ca(___D_reached_13911_new_13932_stored_14008, ___D_reached_13911_new_13932_size_14009, ___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_use_dense_14002, ___D_reached_13911_new_13932_to_sparse_14010)
                            ___D_reached_13911_new_13932_size_14009 = glam_release!(___D_reached_13911_new_13932_size_14009, glam_args)
                            ___D_reached_13911_new_13932_stored_14008 = glam_release!(___D_reached_13911_new_13932_stored_14008, glam_args)
                            if ___D_reached_13911_new_13932_to_sparse_14010[]
                                ___D_reached_13911_new_13932_to_sparse_14010 = glam_release!(___D_reached_13911_new_13932_to_sparse_14010, glam_args)
                                ___D_reached_13911_new_13932_alt_13989 = glam_release!(___D_reached_13911_new_13932_alt_13989, glam_args)
                                ___D_reached_13911_new_13932_alt_13989 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13911_new_13932, 0), ))
                                (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_use_dense_14002, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_d19fcb9aedfd4746810492b3fc36f27a(__D_reached_13911_new_13932, ___D_reached_13911_new_13932_use_dense_14002, __D_bucket_13891_prev_13921, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_alt_13989, finch_size(__D_reached_13911_new_13932, 0))
                            else
                                ___D_reached_13911_new_13932_to_sparse_14010 = glam_release!(___D_reached_13911_new_13932_to_sparse_14010, glam_args)
                            end
                        else
                            ___D_reached_13911_new_13932_alt_13989 = glam_release!(___D_reached_13911_new_13932_alt_13989, glam_args)
                            ___D_reached_13911_new_13932_alt_13989 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13893, 1), ))
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_use_dense_14002, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_70d6ea6d72e645cf98c4e468f95fda8f(__active_13922_alt_13977, _G_L_13893, ___D_reached_13911_new_13932_use_dense_14002, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, _G_H_13896, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_alt_13989, finch_size(__active_13922_alt_13977, 0), finch_size(_G_L_13893, 1))
                        end
                        ___D_reached_13911_new_13932_in_dense_13991 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_284781e8c9414805b5900f6c3e31b3e2(___D_reached_13911_new_13932_use_dense_14002, ___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_in_dense_13991)
                        ___D_reached_13911_new_13932_use_dense_14002 = glam_release!(___D_reached_13911_new_13932_use_dense_14002, glam_args)
                    end
                    if ___D_reached_13911_new_13932_in_dense_13991[]
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_6dca4d7b2246415a978738f918897587(D, __D_reached_13911_new_13932, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, finch_size(D, 0))
                        __active_13922_size_13982 = glam_size(_active_13922, 0)
                        ___D_reached_13911_new_13932_stored_13983 = glam_nnz(__D_reached_13911_new_13932, ___D_reached_13911_new_13932_nnz_count_13992, 0)
                        __active_13922_est_13984 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13922_use_dense_13981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_1b0c399afa23420994321a1e282349cb(___D_reached_13911_new_13932_stored_13983, __active_13922_size_13982, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_est_13984, __active_13922_use_dense_13981)
                        ___D_reached_13911_new_13932_stored_13983 = glam_release!(___D_reached_13911_new_13932_stored_13983, glam_args)
                        __active_13922_est_13984 = glam_release!(__active_13922_est_13984, glam_args)
                        __active_13922_size_13982 = glam_release!(__active_13922_size_13982, glam_args)
                        if __active_13922_use_dense_13981[]
                            __active_13922_nnz_count_13980 = glam_release!(__active_13922_nnz_count_13980, glam_args)
                            _active_13922 = glam_release!(_active_13922, glam_args)
                            _active_13922 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13911_new_13932, 0), ))
                            __active_13922_nnz_count_13980 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_nnz_count_13980, ) = kernel_1b3599f3219f4ff2b60099d19bd3b837(__D_reached_13911_new_13932, __D_bucket_13891_prev_13921, D, _lo_13909, _hi_13910, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _start_13890, _active_13922, __active_13922_nnz_count_13980, finch_size(__D_reached_13911_new_13932, 0))
                            __active_13922_use_dense_13981 = glam_release!(__active_13922_use_dense_13981, glam_args)
                            __active_13922_stored_13985 = glam_nnz(_active_13922, __active_13922_nnz_count_13980, 0)
                            __active_13922_size_13986 = glam_size(_active_13922, 0)
                            __active_13922_use_dense_13981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13922_to_sparse_13987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_to_sparse_13987, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_d4a3550abd3944a88ead8a127b24e24d(__active_13922_stored_13985, __active_13922_size_13986, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_use_dense_13981, __active_13922_to_sparse_13987)
                            __active_13922_size_13986 = glam_release!(__active_13922_size_13986, glam_args)
                            __active_13922_stored_13985 = glam_release!(__active_13922_stored_13985, glam_args)
                            if __active_13922_to_sparse_13987[]
                                __active_13922_to_sparse_13987 = glam_release!(__active_13922_to_sparse_13987, glam_args)
                                __active_13922_alt_13977 = glam_release!(__active_13922_alt_13977, glam_args)
                                __active_13922_alt_13977 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13922, 0), ))
                                (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_890615be8c8a4b4696fa7b2fe4e9907b(_active_13922, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_alt_13977, finch_size(_active_13922, 0))
                            else
                                __active_13922_to_sparse_13987 = glam_release!(__active_13922_to_sparse_13987, glam_args)
                            end
                        else
                            __active_13922_alt_13977 = glam_release!(__active_13922_alt_13977, glam_args)
                            __active_13922_alt_13977 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13911_new_13932, 0), ))
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_246612df5fe1490eaf7f9bd2528b493d(__D_reached_13911_new_13932, __D_bucket_13891_prev_13921, D, _lo_13909, _hi_13910, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _start_13890, __active_13922_alt_13977, finch_size(__D_reached_13911_new_13932, 0))
                        end
                    else
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_55b134d8fc3b4c05a02de29f690bda58(D, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, finch_size(D, 0))
                        __active_13922_size_13982 = glam_size(_active_13922, 0)
                        ___D_reached_13911_new_13932_stored_13983 = glam_dimension_size(___D_reached_13911_new_13932_alt_13989, 0)
                        __active_13922_est_13984 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13922_use_dense_13981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_1b0c399afa23420994321a1e282349cb(___D_reached_13911_new_13932_stored_13983, __active_13922_size_13982, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_est_13984, __active_13922_use_dense_13981)
                        ___D_reached_13911_new_13932_stored_13983 = glam_release!(___D_reached_13911_new_13932_stored_13983, glam_args)
                        __active_13922_est_13984 = glam_release!(__active_13922_est_13984, glam_args)
                        __active_13922_size_13982 = glam_release!(__active_13922_size_13982, glam_args)
                        if __active_13922_use_dense_13981[]
                            __active_13922_nnz_count_13980 = glam_release!(__active_13922_nnz_count_13980, glam_args)
                            _active_13922 = glam_release!(_active_13922, glam_args)
                            _active_13922 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13911_new_13932_alt_13989, 0), ))
                            __active_13922_nnz_count_13980 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_nnz_count_13980, ) = kernel_3d549422fdc14d7e8a4a9bf7a914dd55(___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, D, _lo_13909, _hi_13910, ___D_reached_13911_new_13932_in_dense_13991, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _start_13890, _active_13922, __active_13922_nnz_count_13980, finch_size(___D_reached_13911_new_13932_alt_13989, 0))
                            __active_13922_use_dense_13981 = glam_release!(__active_13922_use_dense_13981, glam_args)
                            __active_13922_stored_13985 = glam_nnz(_active_13922, __active_13922_nnz_count_13980, 0)
                            __active_13922_size_13986 = glam_size(_active_13922, 0)
                            __active_13922_use_dense_13981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13922_to_sparse_13987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_to_sparse_13987, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_d4a3550abd3944a88ead8a127b24e24d(__active_13922_stored_13985, __active_13922_size_13986, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_use_dense_13981, __active_13922_to_sparse_13987)
                            __active_13922_size_13986 = glam_release!(__active_13922_size_13986, glam_args)
                            __active_13922_stored_13985 = glam_release!(__active_13922_stored_13985, glam_args)
                            if __active_13922_to_sparse_13987[]
                                __active_13922_to_sparse_13987 = glam_release!(__active_13922_to_sparse_13987, glam_args)
                                __active_13922_alt_13977 = glam_release!(__active_13922_alt_13977, glam_args)
                                __active_13922_alt_13977 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13922, 0), ))
                                (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_890615be8c8a4b4696fa7b2fe4e9907b(_active_13922, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_alt_13977, finch_size(_active_13922, 0))
                            else
                                __active_13922_to_sparse_13987 = glam_release!(__active_13922_to_sparse_13987, glam_args)
                            end
                        else
                            __active_13922_alt_13977 = glam_release!(__active_13922_alt_13977, glam_args)
                            __active_13922_alt_13977 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_13911_new_13932_alt_13989, 0), ))
                            (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_a9fab314b5884589b861d04df131bfe6(___D_reached_13911_new_13932_alt_13989, __D_bucket_13891_prev_13921, D, _lo_13909, _hi_13910, ___D_reached_13911_new_13932_in_dense_13991, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _start_13890, __active_13922_alt_13977, finch_size(___D_reached_13911_new_13932_alt_13989, 0))
                        end
                    end
                    __active_13922_in_dense_13979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_in_dense_13979, __active_13922_use_dense_13981, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_ef5871c9c1b84503be113cc433211c3b(__active_13922_use_dense_13981, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_in_dense_13979)
                    if __active_13922_use_dense_13981[]
                        __active_13922_use_dense_13981 = glam_release!(__active_13922_use_dense_13981, glam_args)
                        _changed_13933 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_in_dense_13979, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _changed_13933, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_c9532a04981b40c99d2a73b2e56a187e(_active_13922, D, _lo_13909, _hi_13910, __D_bucket_13891_prev_13921, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_in_dense_13979, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _start_13890, _changed_13933, finch_size(_active_13922, 0))
                    else
                        __active_13922_use_dense_13981 = glam_release!(__active_13922_use_dense_13981, glam_args)
                        _changed_13933 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_bucket_13891_prev_13921, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_in_dense_13979, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _changed_13933, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_252c37a12b014f33a798ebe96c0ff913(__active_13922_alt_13977, D, _lo_13909, _hi_13910, __D_bucket_13891_prev_13921, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_in_dense_13979, _G_H_13896, _G_L_13893, _active_13922, _bucket_13907, _delta_13889, _start_13890, _changed_13933, finch_size(__active_13922_alt_13977, 0))
                    end
                end
                _changed_13933 = glam_release!(_changed_13933, glam_args)
                __active_13922_in_alt_13988 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, __active_13922_in_alt_13988, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_c803f71117c2457ba0be7eaf72c1e300(__active_13922_in_dense_13979, ___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_dense_13991, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __active_13922_in_alt_13988)
                __D_bucket_13891_prev_13921 = glam_release!(__D_bucket_13891_prev_13921, glam_args)
                __active_13922_in_dense_13979 = glam_release!(__active_13922_in_dense_13979, glam_args)
                __active_13922_nnz_count_13980 = glam_release!(__active_13922_nnz_count_13980, glam_args)
                _active_13922 = glam_release!(_active_13922, glam_args)
                if __active_13922_in_alt_13988[]
                    __active_13922_in_alt_13988 = glam_release!(__active_13922_in_alt_13988, glam_args)
                else
                    __active_13922_in_alt_13988 = glam_release!(__active_13922_in_alt_13988, glam_args)
                end
                ___D_reached_13911_new_13932_in_alt_14011 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13911_new_13932_alt_13989, ___D_reached_13911_new_13932_in_alt_14011, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ) = kernel_22f94cae9f0a41e781dd18666280c466(___D_reached_13911_new_13932_in_dense_13991, ___D_reached_13911_new_13932_alt_13989, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_in_alt_14011)
                ___D_reached_13911_new_13932_in_dense_13991 = glam_release!(___D_reached_13911_new_13932_in_dense_13991, glam_args)
                if ___D_reached_13911_new_13932_in_alt_14011[]
                    ___D_reached_13911_new_13932_in_alt_14011 = glam_release!(___D_reached_13911_new_13932_in_alt_14011, glam_args)
                    ___D_reached_13911_new_13932_nnz_count_13992 = glam_release!(___D_reached_13911_new_13932_nnz_count_13992, glam_args)
                    __D_reached_13911_new_13932 = glam_release!(__D_reached_13911_new_13932, glam_args)
                    __D_reached_13911_new_13932 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13911_new_13932_alt_13989, 0), ))
                    ___D_reached_13911_new_13932_nnz_count_13992 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (___D_reached_13911_new_13932_alt_13989, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, ___D_reached_13911_new_13932_nnz_count_13992, ) = kernel_db1922483076423d9d41096d2722ef7b(___D_reached_13911_new_13932_alt_13989, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _bucket_13907, _delta_13889, _hi_13910, _lo_13909, _start_13890, D, __D_reached_13911_new_13932, ___D_reached_13911_new_13932_nnz_count_13992, finch_size(___D_reached_13911_new_13932_alt_13989, 0))
                else
                    ___D_reached_13911_new_13932_in_alt_14011 = glam_release!(___D_reached_13911_new_13932_in_alt_14011, glam_args)
                end
                _D_bucket_13891 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_13913 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_13908 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13915 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13911_new_13932_alt_13989, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_H_13896, _G_L_13893, _bucket_13907, _condition_13915, _delta_13889, _start_13890, D, ) = kernel_917ad7eca7e24beebc3e8131a9460675(D, _lo_13909, _hi_13910, _G_H_13896, _bucket_13907, _start_13890, _delta_13889, ___D_reached_13911_new_13932_alt_13989, __D_reached_13911_new_13932, __G_L_13893_stored_13997, __G_L_13893_stored_14006, __active_13922_alt_13977, _G_L_13893, _D_bucket_13891, _D_reached_heavy_13913, _remaining_13908, _condition_13915, finch_size(D, 0))
                _D_bucket_13891 = glam_release!(_D_bucket_13891, glam_args)
                _D_reached_heavy_13913 = glam_release!(_D_reached_heavy_13913, glam_args)
                _hi_13910 = glam_release!(_hi_13910, glam_args)
                _lo_13909 = glam_release!(_lo_13909, glam_args)
                _remaining_13908 = glam_release!(_remaining_13908, glam_args)
            end
            _condition_13915 = glam_release!(_condition_13915, glam_args)
            ___D_reached_13911_new_13932_alt_13989 = glam_release!(___D_reached_13911_new_13932_alt_13989, glam_args)
            ___D_reached_13911_new_13932_nnz_count_13992 = glam_release!(___D_reached_13911_new_13932_nnz_count_13992, glam_args)
            __D_reached_13911_new_13932 = glam_release!(__D_reached_13911_new_13932, glam_args)
            __G_L_13893_stored_13997 = glam_release!(__G_L_13893_stored_13997, glam_args)
            __G_L_13893_stored_14006 = glam_release!(__G_L_13893_stored_14006, glam_args)
            __active_13922_alt_13977 = glam_release!(__active_13922_alt_13977, glam_args)
            _G_H_13896 = glam_release!(_G_H_13896, glam_args)
            _G_L_13893 = glam_release!(_G_L_13893, glam_args)
            _bucket_13907 = glam_release!(_bucket_13907, glam_args)
            _delta_13889 = glam_release!(_delta_13889, glam_args)
            _start_13890 = glam_release!(_start_13890, glam_args)
        end
    else
        _condition_13918 = glam_release!(_condition_13918, glam_args)
        _active_13926 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _D_prev_13925 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        __active_13926_nnz_count_14015 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_D_prev_13925, _active_13926, D, D_new, G, __active_13926_nnz_count_14015, ) = kernel_c66c0378a67344649a3c51b45f69de77(D, D_new, G, _active_13926, _D_prev_13925, __active_13926_nnz_count_14015, finch_size(D, 0))
        _init_arg_13941 = glam_size(D_new, 0)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_13937 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13941[]))), Int(_init_arg_13941[])))
        _init_arg_13941 = glam_release!(_init_arg_13941, glam_args)
        __D_new_new_13937_nnz_count_14028 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_13938 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_new_new_13937, _D_prev_13925, _active_13926, _changed_13938, D, G, ) = kernel_9da2961818c442129b1e88131104bb2f(_D_new_new_13937, _D_prev_13925, _active_13926, D, G, _changed_13938)
        _init_arg_14013 = glam_size(_active_13926, 0)
        __active_13926_alt_14012 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14013[]))), Int(_init_arg_14013[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14013[])), Finch.PlusOneVector(Int64[])))
        _init_arg_14013 = glam_release!(_init_arg_14013, glam_args)
        __active_13926_in_dense_14014 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_13926_alt_14012, __active_13926_in_dense_14014, _D_new_new_13937, _D_prev_13925, _active_13926, _changed_13938, D, G, ) = kernel_af22e2e12f6441e5be1a1f53818f8e41(__active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _active_13926, _changed_13938, D, G, __active_13926_in_dense_14014)
        _init_arg_14026 = glam_size(_D_new_new_13937, 0)
        __D_new_new_13937_alt_14025 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14026[]))), Int(_init_arg_14026[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14026[])), Finch.PlusOneVector(Int64[])))
        _init_arg_14026 = glam_release!(_init_arg_14026, glam_args)
        __D_new_new_13937_in_dense_14027 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_in_dense_14014, _D_new_new_13937, _D_prev_13925, _active_13926, _changed_13938, D, G, ) = kernel_d775da8e6bf14bb7a271f006b00b8e8c(__D_new_new_13937_alt_14025, __active_13926_alt_14012, __active_13926_in_dense_14014, _D_new_new_13937, _D_prev_13925, _active_13926, _changed_13938, D, G, __D_new_new_13937_in_dense_14027)
        _G_stored_14033 = glam_dimension_size(G, 1)
        _G_stored_14042 = glam_dimension_size(G, 1)
        while _changed_13938[]
            _changed_13938 = glam_release!(_changed_13938, glam_args)
            __D_new_new_13937_in_dense_14027 = glam_release!(__D_new_new_13937_in_dense_14027, glam_args)
            if __active_13926_in_dense_14014[]
                __active_13926_in_dense_14014 = glam_release!(__active_13926_in_dense_14014, glam_args)
                __D_new_new_13937_size_14030 = glam_size(_D_new_new_13937, 0)
                __active_13926_stored_14031 = glam_nnz(_active_13926, __active_13926_nnz_count_14015, 0)
                _G_size_14032 = glam_size(G, 0)
                __D_new_new_13937_est_14034 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_13937_use_dense_14029 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13937_alt_14025, __D_new_new_13937_use_dense_14029, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_4c68e2e2f7084ca08e17dceb02b55a67(__active_13926_stored_14031, _G_size_14032, _G_stored_14033, __D_new_new_13937_size_14030, __D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_est_14034, __D_new_new_13937_use_dense_14029)
                __D_new_new_13937_est_14034 = glam_release!(__D_new_new_13937_est_14034, glam_args)
                __D_new_new_13937_size_14030 = glam_release!(__D_new_new_13937_size_14030, glam_args)
                __active_13926_stored_14031 = glam_release!(__active_13926_stored_14031, glam_args)
                _G_size_14032 = glam_release!(_G_size_14032, glam_args)
                if __D_new_new_13937_use_dense_14029[]
                    __D_new_new_13937_nnz_count_14028 = glam_release!(__D_new_new_13937_nnz_count_14028, glam_args)
                    _D_new_new_13937 = glam_release!(_D_new_new_13937, glam_args)
                    _D_new_new_13937 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_13937_nnz_count_14028 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_nnz_count_14028, ) = kernel_35055635c23647ce956052665d4ebd77(_active_13926, G, __D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_prev_13925, _G_stored_14033, _G_stored_14042, D, _D_new_new_13937, __D_new_new_13937_nnz_count_14028, finch_size(_active_13926, 0), finch_size(G, 1))
                    __D_new_new_13937_use_dense_14029 = glam_release!(__D_new_new_13937_use_dense_14029, glam_args)
                    __D_new_new_13937_stored_14035 = glam_nnz(_D_new_new_13937, __D_new_new_13937_nnz_count_14028, 0)
                    __D_new_new_13937_size_14036 = glam_size(_D_new_new_13937, 0)
                    __D_new_new_13937_use_dense_14029 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_13937_to_sparse_14037 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_to_sparse_14037, __D_new_new_13937_use_dense_14029, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_99576399e09642b18d3adb54ce942cb7(__D_new_new_13937_stored_14035, __D_new_new_13937_size_14036, __D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_use_dense_14029, __D_new_new_13937_to_sparse_14037)
                    __D_new_new_13937_size_14036 = glam_release!(__D_new_new_13937_size_14036, glam_args)
                    __D_new_new_13937_stored_14035 = glam_release!(__D_new_new_13937_stored_14035, glam_args)
                    if __D_new_new_13937_to_sparse_14037[]
                        __D_new_new_13937_to_sparse_14037 = glam_release!(__D_new_new_13937_to_sparse_14037, glam_args)
                        __D_new_new_13937_alt_14025 = glam_release!(__D_new_new_13937_alt_14025, glam_args)
                        __D_new_new_13937_alt_14025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13937, 0), ))
                        (__D_new_new_13937_alt_14025, __D_new_new_13937_use_dense_14029, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_41e2fce8d2af49fbad3b539a47db59ce(_D_new_new_13937, __D_new_new_13937_use_dense_14029, __active_13926_alt_14012, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_alt_14025, finch_size(_D_new_new_13937, 0))
                    else
                        __D_new_new_13937_to_sparse_14037 = glam_release!(__D_new_new_13937_to_sparse_14037, glam_args)
                    end
                else
                    __D_new_new_13937_alt_14025 = glam_release!(__D_new_new_13937_alt_14025, glam_args)
                    __D_new_new_13937_alt_14025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_use_dense_14029, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_b3ec314e4d974dacb50ba27306486f7e(_active_13926, G, __D_new_new_13937_use_dense_14029, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, D, __D_new_new_13937_alt_14025, finch_size(_active_13926, 0), finch_size(G, 1))
                end
                __D_new_new_13937_in_dense_14027 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_878e561626df4f989d4df1843c005167(__D_new_new_13937_use_dense_14029, __D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_in_dense_14027)
                __D_new_new_13937_use_dense_14029 = glam_release!(__D_new_new_13937_use_dense_14029, glam_args)
            else
                __active_13926_in_dense_14014 = glam_release!(__active_13926_in_dense_14014, glam_args)
                __D_new_new_13937_size_14039 = glam_size(_D_new_new_13937, 0)
                ___active_13926_alt_14012_stored_14040 = glam_dimension_size(__active_13926_alt_14012, 0)
                _G_size_14041 = glam_size(G, 0)
                __D_new_new_13937_est_14043 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_13937_use_dense_14038 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13937_alt_14025, __D_new_new_13937_use_dense_14038, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_521c07e36730448181fb7dbb4ef4f61e(___active_13926_alt_14012_stored_14040, _G_size_14041, _G_stored_14042, __D_new_new_13937_size_14039, __D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _active_13926, D, G, __D_new_new_13937_est_14043, __D_new_new_13937_use_dense_14038)
                ___active_13926_alt_14012_stored_14040 = glam_release!(___active_13926_alt_14012_stored_14040, glam_args)
                __D_new_new_13937_est_14043 = glam_release!(__D_new_new_13937_est_14043, glam_args)
                __D_new_new_13937_size_14039 = glam_release!(__D_new_new_13937_size_14039, glam_args)
                _G_size_14041 = glam_release!(_G_size_14041, glam_args)
                if __D_new_new_13937_use_dense_14038[]
                    __D_new_new_13937_nnz_count_14028 = glam_release!(__D_new_new_13937_nnz_count_14028, glam_args)
                    _D_new_new_13937 = glam_release!(_D_new_new_13937, glam_args)
                    _D_new_new_13937 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_13937_nnz_count_14028 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_nnz_count_14028, ) = kernel_c5d36496490142d8a19f4edb0e8c8af0(__active_13926_alt_14012, G, __D_new_new_13937_alt_14025, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, _D_new_new_13937, __D_new_new_13937_nnz_count_14028, finch_size(__active_13926_alt_14012, 0), finch_size(G, 1))
                    __D_new_new_13937_use_dense_14038 = glam_release!(__D_new_new_13937_use_dense_14038, glam_args)
                    __D_new_new_13937_stored_14044 = glam_nnz(_D_new_new_13937, __D_new_new_13937_nnz_count_14028, 0)
                    __D_new_new_13937_size_14045 = glam_size(_D_new_new_13937, 0)
                    __D_new_new_13937_use_dense_14038 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_13937_to_sparse_14046 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_to_sparse_14046, __D_new_new_13937_use_dense_14038, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_99576399e09642b18d3adb54ce942cb7(__D_new_new_13937_stored_14044, __D_new_new_13937_size_14045, __D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_use_dense_14038, __D_new_new_13937_to_sparse_14046)
                    __D_new_new_13937_size_14045 = glam_release!(__D_new_new_13937_size_14045, glam_args)
                    __D_new_new_13937_stored_14044 = glam_release!(__D_new_new_13937_stored_14044, glam_args)
                    if __D_new_new_13937_to_sparse_14046[]
                        __D_new_new_13937_to_sparse_14046 = glam_release!(__D_new_new_13937_to_sparse_14046, glam_args)
                        __D_new_new_13937_alt_14025 = glam_release!(__D_new_new_13937_alt_14025, glam_args)
                        __D_new_new_13937_alt_14025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13937, 0), ))
                        (__D_new_new_13937_alt_14025, __D_new_new_13937_use_dense_14038, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_41e2fce8d2af49fbad3b539a47db59ce(_D_new_new_13937, __D_new_new_13937_use_dense_14038, __active_13926_alt_14012, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_alt_14025, finch_size(_D_new_new_13937, 0))
                    else
                        __D_new_new_13937_to_sparse_14046 = glam_release!(__D_new_new_13937_to_sparse_14046, glam_args)
                    end
                else
                    __D_new_new_13937_alt_14025 = glam_release!(__D_new_new_13937_alt_14025, glam_args)
                    __D_new_new_13937_alt_14025 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_use_dense_14038, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_f2cc6015e09c4c88a8b3d87edb7f0a9d(__active_13926_alt_14012, G, __D_new_new_13937_use_dense_14038, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, __D_new_new_13937_alt_14025, finch_size(__active_13926_alt_14012, 0), finch_size(G, 1))
                end
                __D_new_new_13937_in_dense_14027 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_878e561626df4f989d4df1843c005167(__D_new_new_13937_use_dense_14038, __D_new_new_13937_alt_14025, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __D_new_new_13937_in_dense_14027)
                __D_new_new_13937_use_dense_14038 = glam_release!(__D_new_new_13937_use_dense_14038, glam_args)
            end
            if __D_new_new_13937_in_dense_14027[]
                (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_ea0d70c35a5f4abda974c64f1cb07286(D, _D_new_new_13937, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, G, finch_size(D, 0))
                __active_13926_size_14017 = glam_size(_active_13926, 0)
                _D_stored_14018 = glam_dimension_size(D, 0)
                __D_new_new_13937_stored_14019 = glam_nnz(_D_new_new_13937, __D_new_new_13937_nnz_count_14028, 0)
                __active_13926_est_14020 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13926_use_dense_14016 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_e15166cd3970485388941d326e5444a3(_D_stored_14018, __D_new_new_13937_stored_14019, __active_13926_size_14017, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __active_13926_est_14020, __active_13926_use_dense_14016)
                __D_new_new_13937_stored_14019 = glam_release!(__D_new_new_13937_stored_14019, glam_args)
                __active_13926_est_14020 = glam_release!(__active_13926_est_14020, glam_args)
                __active_13926_size_14017 = glam_release!(__active_13926_size_14017, glam_args)
                _D_stored_14018 = glam_release!(_D_stored_14018, glam_args)
                if __active_13926_use_dense_14016[]
                    __active_13926_nnz_count_14015 = glam_release!(__active_13926_nnz_count_14015, glam_args)
                    _active_13926 = glam_release!(_active_13926, glam_args)
                    _active_13926 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_new_new_13937, 0), ))
                    __active_13926_nnz_count_14015 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __active_13926_nnz_count_14015, ) = kernel_5c05a365c7ce463eb649a4de32f2f2ae(_D_new_new_13937, _D_prev_13925, D, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _G_stored_14033, _G_stored_14042, G, _active_13926, __active_13926_nnz_count_14015, finch_size(_D_new_new_13937, 0))
                    __active_13926_use_dense_14016 = glam_release!(__active_13926_use_dense_14016, glam_args)
                    __active_13926_stored_14021 = glam_nnz(_active_13926, __active_13926_nnz_count_14015, 0)
                    __active_13926_size_14022 = glam_size(_active_13926, 0)
                    __active_13926_use_dense_14016 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13926_to_sparse_14023 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_to_sparse_14023, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_e2975d914b7744f9a41cafe513de9a76(__active_13926_stored_14021, __active_13926_size_14022, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __active_13926_use_dense_14016, __active_13926_to_sparse_14023)
                    __active_13926_size_14022 = glam_release!(__active_13926_size_14022, glam_args)
                    __active_13926_stored_14021 = glam_release!(__active_13926_stored_14021, glam_args)
                    if __active_13926_to_sparse_14023[]
                        __active_13926_to_sparse_14023 = glam_release!(__active_13926_to_sparse_14023, glam_args)
                        __active_13926_alt_14012 = glam_release!(__active_13926_alt_14012, glam_args)
                        __active_13926_alt_14012 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13926, 0), ))
                        (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_f4ba2b8f26e943beb2a3b02529c24f77(_active_13926, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, D, G, __active_13926_alt_14012, finch_size(_active_13926, 0))
                    else
                        __active_13926_to_sparse_14023 = glam_release!(__active_13926_to_sparse_14023, glam_args)
                    end
                else
                    __active_13926_alt_14012 = glam_release!(__active_13926_alt_14012, glam_args)
                    __active_13926_alt_14012 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13937, 0), ))
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_696a6db30b4b43d1abd1587e9bcfa6d7(_D_new_new_13937, _D_prev_13925, D, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_use_dense_14016, _G_stored_14033, _G_stored_14042, _active_13926, G, __active_13926_alt_14012, finch_size(_D_new_new_13937, 0))
                end
            else
                (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_4571e58cdc9d4a89bee4766a28cb9b75(D, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, G, finch_size(D, 0))
                __active_13926_size_14017 = glam_size(_active_13926, 0)
                _D_stored_14018 = glam_dimension_size(D, 0)
                __D_new_new_13937_stored_14019 = glam_dimension_size(__D_new_new_13937_alt_14025, 0)
                __active_13926_est_14020 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13926_use_dense_14016 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_e15166cd3970485388941d326e5444a3(_D_stored_14018, __D_new_new_13937_stored_14019, __active_13926_size_14017, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __active_13926_est_14020, __active_13926_use_dense_14016)
                __D_new_new_13937_stored_14019 = glam_release!(__D_new_new_13937_stored_14019, glam_args)
                __active_13926_est_14020 = glam_release!(__active_13926_est_14020, glam_args)
                __active_13926_size_14017 = glam_release!(__active_13926_size_14017, glam_args)
                _D_stored_14018 = glam_release!(_D_stored_14018, glam_args)
                if __active_13926_use_dense_14016[]
                    __active_13926_nnz_count_14015 = glam_release!(__active_13926_nnz_count_14015, glam_args)
                    _active_13926 = glam_release!(_active_13926, glam_args)
                    _active_13926 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_new_new_13937_alt_14025, 0), ))
                    __active_13926_nnz_count_14015 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __active_13926_nnz_count_14015, ) = kernel_8fe84a7fb4b3485ea8a2f538aaf080b5(__D_new_new_13937_alt_14025, _D_prev_13925, D, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _G_stored_14033, _G_stored_14042, G, _active_13926, __active_13926_nnz_count_14015, finch_size(__D_new_new_13937_alt_14025, 0))
                    __active_13926_use_dense_14016 = glam_release!(__active_13926_use_dense_14016, glam_args)
                    __active_13926_stored_14021 = glam_nnz(_active_13926, __active_13926_nnz_count_14015, 0)
                    __active_13926_size_14022 = glam_size(_active_13926, 0)
                    __active_13926_use_dense_14016 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13926_to_sparse_14023 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_to_sparse_14023, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_e2975d914b7744f9a41cafe513de9a76(__active_13926_stored_14021, __active_13926_size_14022, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __active_13926_use_dense_14016, __active_13926_to_sparse_14023)
                    __active_13926_size_14022 = glam_release!(__active_13926_size_14022, glam_args)
                    __active_13926_stored_14021 = glam_release!(__active_13926_stored_14021, glam_args)
                    if __active_13926_to_sparse_14023[]
                        __active_13926_to_sparse_14023 = glam_release!(__active_13926_to_sparse_14023, glam_args)
                        __active_13926_alt_14012 = glam_release!(__active_13926_alt_14012, glam_args)
                        __active_13926_alt_14012 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13926, 0), ))
                        (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_f4ba2b8f26e943beb2a3b02529c24f77(_active_13926, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, D, G, __active_13926_alt_14012, finch_size(_active_13926, 0))
                    else
                        __active_13926_to_sparse_14023 = glam_release!(__active_13926_to_sparse_14023, glam_args)
                    end
                else
                    __active_13926_alt_14012 = glam_release!(__active_13926_alt_14012, glam_args)
                    __active_13926_alt_14012 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_13937_alt_14025, 0), ))
                    (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_9307198a2c994de2815f5bcae5611aaf(__D_new_new_13937_alt_14025, _D_prev_13925, D, __D_new_new_13937_in_dense_14027, __active_13926_use_dense_14016, _D_new_new_13937, _G_stored_14033, _G_stored_14042, _active_13926, G, __active_13926_alt_14012, finch_size(__D_new_new_13937_alt_14025, 0))
                end
            end
            __active_13926_in_dense_14014 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_in_dense_14014, __active_13926_use_dense_14016, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, ) = kernel_3dceda4522684854b6fec3c7eed73efd(__active_13926_use_dense_14016, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, D, G, __active_13926_in_dense_14014)
            if __active_13926_use_dense_14016[]
                __active_13926_use_dense_14016 = glam_release!(__active_13926_use_dense_14016, glam_args)
                _changed_13938 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_in_dense_14014, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, _changed_13938, D, G, ) = kernel_a0c86aa1cfd64c2486cdcb458433d242(_active_13926, D, _D_prev_13925, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_in_dense_14014, _D_new_new_13937, _G_stored_14033, _G_stored_14042, G, _changed_13938, finch_size(_active_13926, 0))
            else
                __active_13926_use_dense_14016 = glam_release!(__active_13926_use_dense_14016, glam_args)
                _changed_13938 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_alt_14012, __active_13926_in_dense_14014, _D_new_new_13937, _D_prev_13925, _G_stored_14033, _G_stored_14042, _active_13926, _changed_13938, D, G, ) = kernel_75c78c709fc94cdfb56f3d84508fb1a9(__active_13926_alt_14012, D, _D_prev_13925, __D_new_new_13937_alt_14025, __D_new_new_13937_in_dense_14027, __active_13926_in_dense_14014, _D_new_new_13937, _G_stored_14033, _G_stored_14042, _active_13926, G, _changed_13938, finch_size(__active_13926_alt_14012, 0))
            end
        end
        _changed_13938 = glam_release!(_changed_13938, glam_args)
        __active_13926_in_alt_14024 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13937_in_dense_14027, __active_13926_in_alt_14024, D, ) = kernel_47018474b480470796f243ae82da8b0e(__active_13926_in_dense_14014, __D_new_new_13937_in_dense_14027, D, __active_13926_in_alt_14024)
        __D_new_new_13937_alt_14025 = glam_release!(__D_new_new_13937_alt_14025, glam_args)
        __D_new_new_13937_nnz_count_14028 = glam_release!(__D_new_new_13937_nnz_count_14028, glam_args)
        __active_13926_alt_14012 = glam_release!(__active_13926_alt_14012, glam_args)
        __active_13926_in_dense_14014 = glam_release!(__active_13926_in_dense_14014, glam_args)
        __active_13926_nnz_count_14015 = glam_release!(__active_13926_nnz_count_14015, glam_args)
        _D_new_new_13937 = glam_release!(_D_new_new_13937, glam_args)
        _D_prev_13925 = glam_release!(_D_prev_13925, glam_args)
        _G_stored_14033 = glam_release!(_G_stored_14033, glam_args)
        _G_stored_14042 = glam_release!(_G_stored_14042, glam_args)
        _active_13926 = glam_release!(_active_13926, glam_args)
        if __active_13926_in_alt_14024[]
            __active_13926_in_alt_14024 = glam_release!(__active_13926_in_alt_14024, glam_args)
        else
            __active_13926_in_alt_14024 = glam_release!(__active_13926_in_alt_14024, glam_args)
        end
        __D_new_new_13937_in_alt_14047 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13937_in_alt_14047, D, ) = kernel_d7773d2bf98747289eb64dad3008eb81(__D_new_new_13937_in_dense_14027, D, __D_new_new_13937_in_alt_14047)
        __D_new_new_13937_in_dense_14027 = glam_release!(__D_new_new_13937_in_dense_14027, glam_args)
        if __D_new_new_13937_in_alt_14047[]
            __D_new_new_13937_in_alt_14047 = glam_release!(__D_new_new_13937_in_alt_14047, glam_args)
        else
            __D_new_new_13937_in_alt_14047 = glam_release!(__D_new_new_13937_in_alt_14047, glam_args)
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
