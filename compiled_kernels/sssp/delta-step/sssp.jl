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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#13574 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13575 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13575, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{true, Bool}(true)
        v4 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_9c0be39dd80a4ac1b200753aef12a0c7_scalars(v0,v1,v2,v3,v4,v6,v7)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v3 .= true
        for v8 = 1:v6
            for v9 = 1:v7
                v3[] &= (0 <= v2[v9,v8])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v3[]
        return v4,v0,v2
    end
end)

function kernel_9c0be39dd80a4ac1b200753aef12a0c7(v0, v1, v2, v3, v4, v6, v7)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{true, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_results = kernel_9c0be39dd80a4ac1b200753aef12a0c7_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v6, v7)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: #delta#13546, #start#13547, D, G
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13548 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13556 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13573 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13548, #condition#13573, #delta#13546, #start#13547, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{true, Bool}(true)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_7e9aad26efb141c9855862334641dea8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v11 = 1:v7
            for v12 = 1:v8
                let v13 = v0[v12,v11]
                    v5[] &= Finch.or(isequal(v13,Inf),!((v1[] <= v13)))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

function kernel_7e9aad26efb141c9855862334641dea8(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{true, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_7e9aad26efb141c9855862334641dea8_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13557 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13558 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13563 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13557, #condition#13563, #delta#13546, #start#13547, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{Inf, Float64}(Inf)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_82b6072f72bf440cabe96c0fbd815463_scalars(v0,v1,v2,v3,v4,v5,v6)
        v4[] := 0
        v5[] := 1
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v4,v6,v0,v1,v2,v3
    end
end)

function kernel_82b6072f72bf440cabe96c0fbd815463(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_82b6072f72bf440cabe96c0fbd815463_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 4
# arguments: #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13557 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13576 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13557, #changed#13576, #delta#13546, #hi#13560, #lo#13559, #start#13547, D, G
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e338d831f82248b5978a7691cf896e1d_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := (v0[] + (v1[] * v2[]))
        v6[] := (v0[] + ((v1[] + 1) * v2[]))
        v7[] := true
        return v1,v7,v2,v6,v5,v0,v3,v4
    end
end)

function kernel_e338d831f82248b5978a7691cf896e1d(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_e338d831f82248b5978a7691cf896e1d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13557 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13577 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13548 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13561 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13576 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13557, #changed#13576, #delta#13546, #hi#13560, #lo#13559, #start#13547, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{Inf, Float64}(Inf)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = 1
    Finch.@finch_kernel function kernel_f3a731db32254a7f81d98ba37bccbfbd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= Inf
        v8 .= Inf
        for v17 = 1:v11
            let v18 = v0[v17]
                v7[v17] <<Finch.initwrite(Inf)>>= v18
                v8[v17] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v18 >= v1[]),(v18 < v2[])),v18,Inf)
            end
        end
        v9 .= Inf
        for v19 = 1:v11
            let v20 = v8[v19]
                if !isequal(v20,Inf)
                    for v21 = 1:v11
                        let v22 = v3[v21,v19]
                            if !isequal((v20 + v22),Inf)
                                v9[v21] <<min>>= (v20 + v22)
                            end
                        end
                    end
                end
            end
        end
        for v23 = 1:v11
            v0[v23] <<min>>= v9[v23]
        end
        v10 .= false
        for v24 = 1:v11
            v10[] |= !isequal(v0[v24],v7[v24])
        end
        return v4,v10,v5,v2,v1,v6,v0,v3
    end
end)

function kernel_f3a731db32254a7f81d98ba37bccbfbd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_f3a731db32254a7f81d98ba37bccbfbd_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 6
# arguments: #bucket#13557 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13558 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13563 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #bucket#13557, #condition#13563, #delta#13546, #start#13547, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{Inf, Float64}(Inf)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
    Finch.@finch_kernel function kernel_b49360fe41354c0c860493330fb42aab_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v0[] += 1
        v5 .= 0
        for v10 = 1:v7
            let v11 = v1[v10]
                v5[] += Finch.and((v11 >= (v2[] + (v0[] * v3[]))),!isequal(v11,Inf))
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v0,v6,v3,v2,v1,v4
    end
end)

function kernel_b49360fe41354c0c860493330fb42aab(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_b49360fe41354c0c860493330fb42aab_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13548 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13553 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13564 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13565 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13548, #G_H#13553, #G_L#13550, #bucket#13564, #condition#13572, #delta#13546, #start#13547, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_3703446b67b04cd697dbad6dc3c078dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v5 .= Inf
        v6 .= Inf
        for v18 = 1:v10
            for v19 = 1:v11
                let v20 = v1[v19,v18]
                    if !isequal(ifelse(!((v0[] <= v20)),v20,Inf),Inf)
                        v5[v19,v18] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v20)),v20,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v20),v20,Inf),Inf)
                        v6[v19,v18] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v20),v20,Inf)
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

function kernel_3703446b67b04cd697dbad6dc3c078dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_3703446b67b04cd697dbad6dc3c078dc_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13564 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13548 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13553 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13566 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13567 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13548, #G_H#13553, #G_L#13550, #bucket#13564, #changed#13579, #delta#13546, #hi#13567, #lo#13566, #start#13547, D
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ec6a2a0f989a4318ab99222e72cd5e0a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

function kernel_ec6a2a0f989a4318ab99222e72cd5e0a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_ec6a2a0f989a4318ab99222e72cd5e0a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13566 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13567 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13553 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13564 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13580 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13548 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13568 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13548, #G_H#13553, #G_L#13550, #bucket#13564, #changed#13579, #delta#13546, #hi#13567, #lo#13566, #start#13547, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_f56a0d8120844772ae5e4fbacc669e15_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v8 .= Inf
        v9 .= Inf
        for v20 = 1:v12
            let v21 = v0[v20]
                v8[v20] <<Finch.initwrite(Inf)>>= v21
                v9[v20] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v21 >= v1[]),(v21 < v2[])),v21,Inf)
            end
        end
        v10 .= Inf
        for v22 = 1:v12
            let v23 = v9[v22]
                if !isequal(v23,Inf)
                    for v24 = 1:v12
                        let v25 = v3[v24,v22]
                            if !isequal((v23 + v25),Inf)
                                v10[v24] <<min>>= (v23 + v25)
                            end
                        end
                    end
                end
            end
        end
        for v26 = 1:v12
            v0[v26] <<min>>= v10[v26]
        end
        v11 .= false
        for v27 = 1:v12
            v11[] |= !isequal(v0[v27],v8[v27])
        end
        return v9,v4,v3,v5,v11,v6,v2,v1,v7,v0
    end
end)

function kernel_f56a0d8120844772ae5e4fbacc669e15(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_f56a0d8120844772ae5e4fbacc669e15_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 10
# arguments: #D_bucket#13548 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13553 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13564 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13547 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13550 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#13570 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13565 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13572 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13548, #G_H#13553, #G_L#13550, #bucket#13564, #condition#13572, #delta#13546, #start#13547, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d1a59bb35cf14eefbaff1c6ac91a8aa6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v7 .= Inf
        for v17 = 1:v10
            let v18 = v0[v17]
                if !isequal(v18,Inf)
                    for v19 = 1:v12
                        let v20 = v1[v19,v17]
                            if !isequal((v18 + v20),Inf)
                                v7[v19] <<min>>= (v18 + v20)
                            end
                        end
                    end
                end
            end
        end
        for v21 = 1:v12
            v2[v21] <<min>>= v7[v21]
        end
        v3[] += 1
        v8 .= 0
        for v22 = 1:v12
            let v23 = v2[v22]
                v8[] += Finch.and((v23 >= (v4[] + (v3[] * v5[]))),!isequal(v23,Inf))
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v6,v3,v9,v5,v4,v2
    end
end)

function kernel_d1a59bb35cf14eefbaff1c6ac91a8aa6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_d1a59bb35cf14eefbaff1c6ac91a8aa6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 11
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13582 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13582, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_30bca54f38df49488a322891fe097276_scalars(v0,v1,v2)
        v2[] := true
        return v2,v0,v1
    end
end)

function kernel_30bca54f38df49488a322891fe097276(v0, v1, v2)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_30bca54f38df49488a322891fe097276_scalars(v0, v1, glam_s_v2)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13583 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13582 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13582, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = 1
    Finch.@finch_kernel function kernel_9dad7f43e69c4a3698e27c1554f31495_scalars(v0,v1,v2,v3,v4,v5)
        v2 .= Inf
        v3 .= Inf
        for v10 = 1:v5
            let v11 = v0[v10]
                v2[v10] <<Finch.initwrite(Inf)>>= v11
                if !isequal(v11,Inf)
                    for v12 = 1:v5
                        v3[v12] <<min>>= (v11 + v1[v12,v10])
                    end
                end
            end
        end
        for v13 = 1:v5
            v0[v13] <<min>>= v3[v13]
        end
        v4 .= false
        for v14 = 1:v5
            v4[] |= !isequal(v0[v14],v2[v14])
        end
        return v4,v0,v1
    end
end)

function kernel_9dad7f43e69c4a3698e27c1554f31495(v0, v1, v2, v3, v4, v5)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_results = kernel_9dad7f43e69c4a3698e27c1554f31495_scalars(v0, v1, v2, v3, glam_s_v4, v5)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x, glam_results)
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
    local nG0, D, _ok_13574, _condition_13575, _delta_13546, _start_13547, _init_arg_13549, _D_bucket_13548, _ok_13556, _condition_13573, _bucket_13557, _remaining_13558, _condition_13563, _lo_13559, _hi_13560, _changed_13576, _D_prev_13577, _D_reached_13561, _G_L_13550, _G_H_13553, _bucket_13564, _remaining_13565, _condition_13572, _lo_13566, _hi_13567, _changed_13579, _D_prev_13580, _D_reached_13568, _D_reached_heavy_13570, _changed_13582, _D_prev_13583, D_new
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13574 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13575 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_13575, D, G, ) = kernel_9c0be39dd80a4ac1b200753aef12a0c7(D, source, G, _ok_13574, _condition_13575, finch_size(G, 0), finch_size(G, 1))
    _ok_13574 = glam_release!(_ok_13574, glam_args)
    if _condition_13575[]
        _condition_13575 = glam_release!(_condition_13575, glam_args)
        _delta_13546 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13547 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_delta_13546, _start_13547, D, G, ) = kernel_e8bdaf6e9d19406eb3b1cafa7db11477(D, G, _delta_13546, _start_13547, finch_size(D, 0))
        _init_arg_13549 = glam_size(D, 0)
        _D_bucket_13548 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13549[]))), Int(_init_arg_13549[])))
        _init_arg_13549 = glam_release!(_init_arg_13549, glam_args)
        _ok_13556 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13573 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_bucket_13548, _condition_13573, _delta_13546, _start_13547, D, G, ) = kernel_7e9aad26efb141c9855862334641dea8(G, _delta_13546, _D_bucket_13548, _start_13547, D, _ok_13556, _condition_13573, finch_size(G, 0), finch_size(G, 1))
        _ok_13556 = glam_release!(_ok_13556, glam_args)
        if _condition_13573[]
            _condition_13573 = glam_release!(_condition_13573, glam_args)
            _bucket_13557 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13558 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13563 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_bucket_13557, _condition_13563, _delta_13546, _start_13547, D, G, ) = kernel_82b6072f72bf440cabe96c0fbd815463(_delta_13546, _start_13547, D, G, _bucket_13557, _remaining_13558, _condition_13563)
            _D_bucket_13548 = glam_release!(_D_bucket_13548, glam_args)
            _remaining_13558 = glam_release!(_remaining_13558, glam_args)
            while _condition_13563[]
                _condition_13563 = glam_release!(_condition_13563, glam_args)
                _lo_13559 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13560 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13576 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_bucket_13557, _changed_13576, _delta_13546, _hi_13560, _lo_13559, _start_13547, D, G, ) = kernel_e338d831f82248b5978a7691cf896e1d(_start_13547, _bucket_13557, _delta_13546, D, G, _lo_13559, _hi_13560, _changed_13576)
                while _changed_13576[]
                    _changed_13576 = glam_release!(_changed_13576, glam_args)
                    _D_prev_13577 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13548 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13561 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_13576 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (_bucket_13557, _changed_13576, _delta_13546, _hi_13560, _lo_13559, _start_13547, D, G, ) = kernel_f3a731db32254a7f81d98ba37bccbfbd(D, _lo_13559, _hi_13560, G, _bucket_13557, _delta_13546, _start_13547, _D_prev_13577, _D_bucket_13548, _D_reached_13561, _changed_13576, finch_size(D, 0))
                    _D_bucket_13548 = glam_release!(_D_bucket_13548, glam_args)
                    _D_prev_13577 = glam_release!(_D_prev_13577, glam_args)
                    _D_reached_13561 = glam_release!(_D_reached_13561, glam_args)
                end
                _changed_13576 = glam_release!(_changed_13576, glam_args)
                _remaining_13558 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13563 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_bucket_13557, _condition_13563, _delta_13546, _start_13547, D, G, ) = kernel_b49360fe41354c0c860493330fb42aab(_bucket_13557, D, _start_13547, _delta_13546, G, _remaining_13558, _condition_13563, finch_size(D, 0))
                _hi_13560 = glam_release!(_hi_13560, glam_args)
                _lo_13559 = glam_release!(_lo_13559, glam_args)
                _remaining_13558 = glam_release!(_remaining_13558, glam_args)
            end
            _condition_13563 = glam_release!(_condition_13563, glam_args)
            _bucket_13557 = glam_release!(_bucket_13557, glam_args)
            _delta_13546 = glam_release!(_delta_13546, glam_args)
            _start_13547 = glam_release!(_start_13547, glam_args)
        else
            _condition_13573 = glam_release!(_condition_13573, glam_args)
            _G_L_13550 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13553 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_13564 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13565 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13572 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13548, _G_H_13553, _G_L_13550, _bucket_13564, _condition_13572, _delta_13546, _start_13547, D, ) = kernel_3703446b67b04cd697dbad6dc3c078dc(_delta_13546, G, _D_bucket_13548, _start_13547, D, _G_L_13550, _G_H_13553, _bucket_13564, _remaining_13565, _condition_13572, finch_size(G, 0), finch_size(G, 1))
            _remaining_13565 = glam_release!(_remaining_13565, glam_args)
            while _condition_13572[]
                _condition_13572 = glam_release!(_condition_13572, glam_args)
                _lo_13566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13567 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_13548, _G_H_13553, _G_L_13550, _bucket_13564, _changed_13579, _delta_13546, _hi_13567, _lo_13566, _start_13547, D, ) = kernel_ec6a2a0f989a4318ab99222e72cd5e0a(_start_13547, _bucket_13564, _delta_13546, _D_bucket_13548, _G_H_13553, _G_L_13550, D, _lo_13566, _hi_13567, _changed_13579)
                while _changed_13579[]
                    _changed_13579 = glam_release!(_changed_13579, glam_args)
                    _D_bucket_13548 = glam_release!(_D_bucket_13548, glam_args)
                    _D_prev_13580 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13548 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13568 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_13579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (_D_bucket_13548, _G_H_13553, _G_L_13550, _bucket_13564, _changed_13579, _delta_13546, _hi_13567, _lo_13566, _start_13547, D, ) = kernel_f56a0d8120844772ae5e4fbacc669e15(D, _lo_13566, _hi_13567, _G_L_13550, _G_H_13553, _bucket_13564, _delta_13546, _start_13547, _D_prev_13580, _D_bucket_13548, _D_reached_13568, _changed_13579, finch_size(D, 0))
                    _D_prev_13580 = glam_release!(_D_prev_13580, glam_args)
                    _D_reached_13568 = glam_release!(_D_reached_13568, glam_args)
                end
                _changed_13579 = glam_release!(_changed_13579, glam_args)
                _D_reached_heavy_13570 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13553, 1), ))
                _remaining_13565 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13572 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_13548, _G_H_13553, _G_L_13550, _bucket_13564, _condition_13572, _delta_13546, _start_13547, D, ) = kernel_d1a59bb35cf14eefbaff1c6ac91a8aa6(_D_bucket_13548, _G_H_13553, D, _bucket_13564, _start_13547, _delta_13546, _G_L_13550, _D_reached_heavy_13570, _remaining_13565, _condition_13572, finch_size(_D_bucket_13548, 0), finch_size(_G_H_13553, 1))
                _D_reached_heavy_13570 = glam_release!(_D_reached_heavy_13570, glam_args)
                _hi_13567 = glam_release!(_hi_13567, glam_args)
                _lo_13566 = glam_release!(_lo_13566, glam_args)
                _remaining_13565 = glam_release!(_remaining_13565, glam_args)
            end
            _condition_13572 = glam_release!(_condition_13572, glam_args)
            _D_bucket_13548 = glam_release!(_D_bucket_13548, glam_args)
            _G_H_13553 = glam_release!(_G_H_13553, glam_args)
            _G_L_13550 = glam_release!(_G_L_13550, glam_args)
            _bucket_13564 = glam_release!(_bucket_13564, glam_args)
            _delta_13546 = glam_release!(_delta_13546, glam_args)
            _start_13547 = glam_release!(_start_13547, glam_args)
        end
    else
        _condition_13575 = glam_release!(_condition_13575, glam_args)
        _changed_13582 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_13582, D, G, ) = kernel_30bca54f38df49488a322891fe097276(D, G, _changed_13582)
        while _changed_13582[]
            _changed_13582 = glam_release!(_changed_13582, glam_args)
            _D_prev_13583 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_13582 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_changed_13582, D, G, ) = kernel_9dad7f43e69c4a3698e27c1554f31495(D, G, _D_prev_13583, D_new, _changed_13582, finch_size(D, 0))
            _D_prev_13583 = glam_release!(_D_prev_13583, glam_args)
            D_new = glam_release!(D_new, glam_args)
        end
        _changed_13582 = glam_release!(_changed_13582, glam_args)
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
