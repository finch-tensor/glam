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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19399 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19400 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#19400, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{true, Bool}(true)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = 1
        v6 = 1
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_10878e09a52446c9b0024f3d44d38e6a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v2 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v2[v12,v11] <<Finch.initwrite(Inf)>>= ifelse(v0[v12,v11],0.0,Inf)
            end
        end
        v3 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                v3[] &= (0 <= v1[v14,v13])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v2,v1
    end
end)

function kernel_10878e09a52446c9b0024f3d44d38e6a(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v3 = Finch.Scalar{true, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_results = kernel_10878e09a52446c9b0024f3d44d38e6a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: #delta#19367, #start#19368, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_87c6618b843b4ce6a680c213d976ca9c_scalars(v0,v1,v2,v3,v4,v5)
        v2[] := 2.0
        v3 .= Inf
        for v8 = 1:v4
            for v9 = 1:v5
                v3[] <<min>>= v0[v9,v8]
            end
        end
        return v2,v3,v0,v1
    end
end)

function kernel_87c6618b843b4ce6a680c213d976ca9c(v0, v1, v2, v3, v4, v5)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_results = kernel_87c6618b843b4ce6a680c213d976ca9c_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19378 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19398 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19369, #condition#19398, #delta#19367, #start#19368, D, G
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
    Finch.@finch_kernel function kernel_4a9d4ce33c9248879159dd038f99991f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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

function kernel_4a9d4ce33c9248879159dd038f99991f(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{true, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_4a9d4ce33c9248879159dd038f99991f_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19379 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19380 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19386 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#19379, #condition#19386, #delta#19367, #start#19368, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{Inf, Float64}(Inf)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_1cd83cbaff5741619be1fae0b3fa9fff_scalars(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

function kernel_1cd83cbaff5741619be1fae0b3fa9fff(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_1cd83cbaff5741619be1fae0b3fa9fff_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 4
# arguments: #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19379 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19382 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#19401 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#19379, #changed#19401, #delta#19367, #hi#19382, #lo#19381, #start#19368, D, G
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2fd694dade934feea9293c8cf659111f_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

function kernel_2fd694dade934feea9293c8cf659111f(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_2fd694dade934feea9293c8cf659111f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19381 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19382 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19379 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#19402 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19383 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#19401 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#19379, #changed#19401, #delta#19367, #hi#19382, #lo#19381, #start#19368, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{Inf, Float64}(Inf)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_b947ae898b8145f78c58195401766d0f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v7 .= Inf
        v8 .= Inf
        for v21 = 1:v11
            for v22 = 1:v12
                let v23 = v0[v22,v21]
                    v7[v22,v21] <<Finch.initwrite(Inf)>>= v23
                    v8[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v23 >= v1[]),(v23 < v2[])),v23,Inf)
                end
            end
        end
        v9 .= Inf
        for v24 = 1:v11
            for v25 = 1:v12
                let v26 = v8[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v12
                            let v28 = v3[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v29 = 1:v11
            for v30 = 1:v12
                v0[v30,v29] <<min>>= v9[v30,v29]
            end
        end
        v10 .= false
        for v31 = 1:v11
            for v32 = 1:v12
                v10[] |= !isequal(v0[v32,v31],v7[v32,v31])
            end
        end
        return v4,v10,v5,v2,v1,v6,v0,v3
    end
end)

function kernel_b947ae898b8145f78c58195401766d0f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_b947ae898b8145f78c58195401766d0f_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 6
# arguments: #bucket#19379 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#19380 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19386 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#19379, #condition#19386, #delta#19367, #start#19368, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{Inf, Float64}(Inf)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_f5ffae3914ce4ce0838197673e1f57c6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0[] += 1
        v5 .= 0
        for v11 = 1:v7
            for v12 = 1:v8
                let v13 = v1[v12,v11]
                    v5[] += Finch.and((v13 >= (v2[] + (v0[] * v3[]))),!isequal(v13,Inf))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v0,v6,v3,v2,v1,v4
    end
end)

function kernel_f5ffae3914ce4ce0838197673e1f57c6(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_f5ffae3914ce4ce0838197673e1f57c6_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19372 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#19375 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19387 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19388 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19397 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19369, #G_H#19375, #G_L#19372, #bucket#19387, #condition#19397, #delta#19367, #start#19368, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_54879f8f9f9c469d8628a21430d55b65_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v5 .= Inf
        v6 .= Inf
        for v20 = 1:v10
            for v21 = 1:v11
                let v22 = v1[v21,v20]
                    if !isequal(ifelse(!((v0[] <= v22)),v22,Inf),Inf)
                        v5[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v22)),v22,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v22),v22,Inf),Inf)
                        v6[v21,v20] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v22),v22,Inf)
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

function kernel_54879f8f9f9c469d8628a21430d55b65(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_54879f8f9f9c469d8628a21430d55b65_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19387 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#19375 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19372 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19389 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19390 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#19405 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19369, #G_H#19375, #G_L#19372, #bucket#19387, #changed#19405, #delta#19367, #hi#19390, #lo#19389, #start#19368, D
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4d922d0e1e434de19db385b50b4c074b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

function kernel_4d922d0e1e434de19db385b50b4c074b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_4d922d0e1e434de19db385b50b4c074b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19389 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19390 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#19372 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#19375 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19387 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#19406 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#19405 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19369, #G_H#19375, #G_L#19372, #bucket#19387, #changed#19405, #delta#19367, #hi#19390, #lo#19389, #start#19368, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_c1eb2c1b7ec54078989d66065ced50c5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v8 .= Inf
        v9 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                let v26 = v0[v25,v24]
                    v8[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    v9[v25,v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v26 >= v1[]),(v26 < v2[])),v26,Inf)
                end
            end
        end
        v10 .= Inf
        for v27 = 1:v12
            for v28 = 1:v13
                let v29 = v9[v28,v27]
                    if !isequal(v29,Inf)
                        for v30 = 1:v13
                            let v31 = v3[v30,v28]
                                if !isequal((v29 + v31),Inf)
                                    v10[v30,v27] <<min>>= (v29 + v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v32 = 1:v12
            for v33 = 1:v13
                v0[v33,v32] <<min>>= v10[v33,v32]
            end
        end
        v11 .= false
        for v34 = 1:v12
            for v35 = 1:v13
                v11[] |= !isequal(v0[v35,v34],v8[v35,v34])
            end
        end
        return v9,v4,v3,v5,v11,v6,v2,v1,v7,v0
    end
end)

function kernel_c1eb2c1b7ec54078989d66065ced50c5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_c1eb2c1b7ec54078989d66065ced50c5_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 10
# arguments: #D_bucket#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#19375 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19387 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19368 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19367 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#19372 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#19394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#19388 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19397 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19369, #G_H#19375, #G_L#19372, #bucket#19387, #condition#19397, #delta#19367, #start#19368, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_e2ec15a840264818a2608221f093a82e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v7 .= Inf
        for v20 = 1:v10
            for v21 = 1:v11
                let v22 = v0[v21,v20]
                    if !isequal(v22,Inf)
                        for v23 = 1:v13
                            let v24 = v1[v23,v21]
                                if !isequal((v22 + v24),Inf)
                                    v7[v23,v20] <<min>>= (v22 + v24)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v25 = 1:v10
            for v26 = 1:v13
                v2[v26,v25] <<min>>= v7[v26,v25]
            end
        end
        v3[] += 1
        v8 .= 0
        for v27 = 1:v10
            for v28 = 1:v13
                let v29 = v2[v28,v27]
                    v8[] += Finch.and((v29 >= (v4[] + (v3[] * v5[]))),!isequal(v29,Inf))
                end
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v6,v3,v9,v5,v4,v2
    end
end)

function kernel_e2ec15a840264818a2608221f093a82e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_e2ec15a840264818a2608221f093a82e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19409 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#19409, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a8c7f89d1c13457ba3cd7a3f1cd86c4c_scalars(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

function kernel_a8c7f89d1c13457ba3cd7a3f1cd86c4c(v0, v1, v2)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_a8c7f89d1c13457ba3cd7a3f1cd86c4c_scalars(v0, v1, glam_s_v2)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19410 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19409 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#19409, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_5633791f435e4e4ca521cc8e78fd8f2f_scalars(v0,v1,v2,v3,v4,v5,v6)
        v2 .= Inf
        v3 .= Inf
        for v13 = 1:v5
            for v14 = 1:v6
                let v15 = v0[v14,v13]
                    v2[v14,v13] <<Finch.initwrite(Inf)>>= v15
                    if !isequal(v15,Inf)
                        for v16 = 1:v6
                            v3[v16,v13] <<min>>= (v15 + v1[v16,v14])
                        end
                    end
                end
            end
        end
        for v17 = 1:v5
            for v18 = 1:v6
                v0[v18,v17] <<min>>= v3[v18,v17]
            end
        end
        v4 .= false
        for v19 = 1:v5
            for v20 = 1:v6
                v4[] |= !isequal(v0[v20,v19],v2[v20,v19])
            end
        end
        return v4,v0,v1
    end
end)

function kernel_5633791f435e4e4ca521cc8e78fd8f2f(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_results = kernel_5633791f435e4e4ca521cc8e78fd8f2f_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x, glam_results)
end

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
    local D, _ok_19399, _condition_19400, _delta_19367, _start_19368, _init_arg_19370, _init_arg_19371, _D_bucket_19369, _ok_19378, _condition_19398, _bucket_19379, _remaining_19380, _condition_19386, _lo_19381, _hi_19382, _changed_19401, _D_prev_19402, _D_reached_19383, _G_L_19372, _G_H_19375, _bucket_19387, _remaining_19388, _condition_19397, _lo_19389, _hi_19390, _changed_19405, _D_prev_19406, _D_reached_19391, _D_reached_heavy_19394, _changed_19409, _D_prev_19410, D_new
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_19399 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_19400 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_19400, D, G, ) = kernel_10878e09a52446c9b0024f3d44d38e6a(S, G, D, _ok_19399, _condition_19400, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_19399 = glam_release!(_ok_19399, glam_args)
    if _condition_19400[]
        _condition_19400 = glam_release!(_condition_19400, glam_args)
        _delta_19367 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_19368 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_delta_19367, _start_19368, D, G, ) = kernel_87c6618b843b4ce6a680c213d976ca9c(D, G, _delta_19367, _start_19368, finch_size(D, 0), finch_size(D, 1))
        _init_arg_19370 = glam_size(D, 0)
        _init_arg_19371 = glam_size(D, 1)
        _D_bucket_19369 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19370[]) * Int(_init_arg_19371[]))), Int(_init_arg_19371[])), Int(_init_arg_19370[])))
        _init_arg_19370 = glam_release!(_init_arg_19370, glam_args)
        _init_arg_19371 = glam_release!(_init_arg_19371, glam_args)
        _ok_19378 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_19398 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_19369, _condition_19398, _delta_19367, _start_19368, D, G, ) = kernel_4a9d4ce33c9248879159dd038f99991f(G, _delta_19367, _D_bucket_19369, _start_19368, D, _ok_19378, _condition_19398, finch_size(G, 0), finch_size(G, 1))
        _ok_19378 = glam_release!(_ok_19378, glam_args)
        if _condition_19398[]
            _condition_19398 = glam_release!(_condition_19398, glam_args)
            _bucket_19379 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19386 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_bucket_19379, _condition_19386, _delta_19367, _start_19368, D, G, ) = kernel_1cd83cbaff5741619be1fae0b3fa9fff(_delta_19367, _start_19368, D, G, _bucket_19379, _remaining_19380, _condition_19386)
            _D_bucket_19369 = glam_release!(_D_bucket_19369, glam_args)
            _remaining_19380 = glam_release!(_remaining_19380, glam_args)
            while _condition_19386[]
                _condition_19386 = glam_release!(_condition_19386, glam_args)
                _lo_19381 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19382 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_19401 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_19379, _changed_19401, _delta_19367, _hi_19382, _lo_19381, _start_19368, D, G, ) = kernel_2fd694dade934feea9293c8cf659111f(_start_19368, _bucket_19379, _delta_19367, D, G, _lo_19381, _hi_19382, _changed_19401)
                while _changed_19401[]
                    _changed_19401 = glam_release!(_changed_19401, glam_args)
                    _D_prev_19402 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_19369 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_19383 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_19401 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_bucket_19379, _changed_19401, _delta_19367, _hi_19382, _lo_19381, _start_19368, D, G, ) = kernel_b947ae898b8145f78c58195401766d0f(D, _lo_19381, _hi_19382, G, _bucket_19379, _delta_19367, _start_19368, _D_prev_19402, _D_bucket_19369, _D_reached_19383, _changed_19401, finch_size(D, 0), finch_size(D, 1))
                    _D_bucket_19369 = glam_release!(_D_bucket_19369, glam_args)
                    _D_prev_19402 = glam_release!(_D_prev_19402, glam_args)
                    _D_reached_19383 = glam_release!(_D_reached_19383, glam_args)
                end
                _changed_19401 = glam_release!(_changed_19401, glam_args)
                _remaining_19380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19386 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_bucket_19379, _condition_19386, _delta_19367, _start_19368, D, G, ) = kernel_f5ffae3914ce4ce0838197673e1f57c6(_bucket_19379, D, _start_19368, _delta_19367, G, _remaining_19380, _condition_19386, finch_size(D, 0), finch_size(D, 1))
                _hi_19382 = glam_release!(_hi_19382, glam_args)
                _lo_19381 = glam_release!(_lo_19381, glam_args)
                _remaining_19380 = glam_release!(_remaining_19380, glam_args)
            end
            _condition_19386 = glam_release!(_condition_19386, glam_args)
            _bucket_19379 = glam_release!(_bucket_19379, glam_args)
            _delta_19367 = glam_release!(_delta_19367, glam_args)
            _start_19368 = glam_release!(_start_19368, glam_args)
        else
            _condition_19398 = glam_release!(_condition_19398, glam_args)
            _G_L_19372 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_19375 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_19387 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19388 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19397 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_19369, _G_H_19375, _G_L_19372, _bucket_19387, _condition_19397, _delta_19367, _start_19368, D, ) = kernel_54879f8f9f9c469d8628a21430d55b65(_delta_19367, G, _D_bucket_19369, _start_19368, D, _G_L_19372, _G_H_19375, _bucket_19387, _remaining_19388, _condition_19397, finch_size(G, 0), finch_size(G, 1))
            _remaining_19388 = glam_release!(_remaining_19388, glam_args)
            while _condition_19397[]
                _condition_19397 = glam_release!(_condition_19397, glam_args)
                _lo_19389 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19390 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_19405 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_19369, _G_H_19375, _G_L_19372, _bucket_19387, _changed_19405, _delta_19367, _hi_19390, _lo_19389, _start_19368, D, ) = kernel_4d922d0e1e434de19db385b50b4c074b(_start_19368, _bucket_19387, _delta_19367, _D_bucket_19369, _G_H_19375, _G_L_19372, D, _lo_19389, _hi_19390, _changed_19405)
                while _changed_19405[]
                    _changed_19405 = glam_release!(_changed_19405, glam_args)
                    _D_bucket_19369 = glam_release!(_D_bucket_19369, glam_args)
                    _D_prev_19406 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_19369 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_19391 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_19405 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (_D_bucket_19369, _G_H_19375, _G_L_19372, _bucket_19387, _changed_19405, _delta_19367, _hi_19390, _lo_19389, _start_19368, D, ) = kernel_c1eb2c1b7ec54078989d66065ced50c5(D, _lo_19389, _hi_19390, _G_L_19372, _G_H_19375, _bucket_19387, _delta_19367, _start_19368, _D_prev_19406, _D_bucket_19369, _D_reached_19391, _changed_19405, finch_size(D, 0), finch_size(D, 1))
                    _D_prev_19406 = glam_release!(_D_prev_19406, glam_args)
                    _D_reached_19391 = glam_release!(_D_reached_19391, glam_args)
                end
                _changed_19405 = glam_release!(_changed_19405, glam_args)
                _D_reached_heavy_19394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_19369, 0), finch_size(_G_H_19375, 1), ))
                _remaining_19388 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19397 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_19369, _G_H_19375, _G_L_19372, _bucket_19387, _condition_19397, _delta_19367, _start_19368, D, ) = kernel_e2ec15a840264818a2608221f093a82e(_D_bucket_19369, _G_H_19375, D, _bucket_19387, _start_19368, _delta_19367, _G_L_19372, _D_reached_heavy_19394, _remaining_19388, _condition_19397, finch_size(_D_bucket_19369, 0), finch_size(_D_bucket_19369, 1), finch_size(_G_H_19375, 1))
                _D_reached_heavy_19394 = glam_release!(_D_reached_heavy_19394, glam_args)
                _hi_19390 = glam_release!(_hi_19390, glam_args)
                _lo_19389 = glam_release!(_lo_19389, glam_args)
                _remaining_19388 = glam_release!(_remaining_19388, glam_args)
            end
            _condition_19397 = glam_release!(_condition_19397, glam_args)
            _D_bucket_19369 = glam_release!(_D_bucket_19369, glam_args)
            _G_H_19375 = glam_release!(_G_H_19375, glam_args)
            _G_L_19372 = glam_release!(_G_L_19372, glam_args)
            _bucket_19387 = glam_release!(_bucket_19387, glam_args)
            _delta_19367 = glam_release!(_delta_19367, glam_args)
            _start_19368 = glam_release!(_start_19368, glam_args)
        end
    else
        _condition_19400 = glam_release!(_condition_19400, glam_args)
        _changed_19409 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_19409, D, G, ) = kernel_a8c7f89d1c13457ba3cd7a3f1cd86c4c(D, G, _changed_19409)
        while _changed_19409[]
            _changed_19409 = glam_release!(_changed_19409, glam_args)
            _D_prev_19410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_19409 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_changed_19409, D, G, ) = kernel_5633791f435e4e4ca521cc8e78fd8f2f(D, G, _D_prev_19410, D_new, _changed_19409, finch_size(D, 0), finch_size(D, 1))
            _D_prev_19410 = glam_release!(_D_prev_19410, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_19409 = glam_release!(_changed_19409, glam_args)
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
