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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19638 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19639 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#19639, D, D_new, G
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
    Finch.@finch_kernel function kernel_d7ae3e6f808d406181091393a588f179_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

function kernel_d7ae3e6f808d406181091393a588f179(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_d7ae3e6f808d406181091393a588f179_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: #delta#19606, #start#19607, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_7b0aefef399f4f79ba00d64a0e40f1af_scalars(v0,v1,v2,v3,v4,v5)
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

function kernel_7b0aefef399f4f79ba00d64a0e40f1af(v0, v1, v2, v3, v4, v5)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_results = kernel_7b0aefef399f4f79ba00d64a0e40f1af_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#19608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19609 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19610 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19617 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19637 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19608, #condition#19637, #delta#19606, #init_arg#19609, #init_arg#19610, #start#19607, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{true, Bool}(true)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_b8787523f83440a3beb6f1b27ef585b3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= true
        for v15 = 1:v9
            for v16 = 1:v10
                let v17 = v0[v16,v15]
                    v7[] &= Finch.or(isequal(v17,Inf),!((v1[] <= v17)))
                end
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v7[]
        return v2,v8,v1,v3,v4,v5,v6,v0
    end
end)

function kernel_b8787523f83440a3beb6f1b27ef585b3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{true, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_b8787523f83440a3beb6f1b27ef585b3_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #D_bucket#19608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19622 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19619 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19608, #D_reached#19622, #bucket#19618, #condition#19625, #delta#19606, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_fcae567bd7c94f5eadf4cbce34ba3e4a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

function kernel_fcae567bd7c94f5eadf4cbce34ba3e4a(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_fcae567bd7c94f5eadf4cbce34ba3e4a_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19649 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19641_in_dense#19675 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19641_nnz_count#19676 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_in_dense#19675, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #changed#19649, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G, ##active#19641_nnz_count#19676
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
    Finch.@finch_kernel function kernel_1f0cb9246417402896950ec2f8800751_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_1f0cb9246417402896950ec2f8800751(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_1f0cb9246417402896950ec2f8800751_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
# arguments: ##active#19641_stored#19697 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_stored#19698 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19699 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_size#19695 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_size#19696 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_est#19701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_use_dense#19694 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_use_dense#19694, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_45feeb76dd8041e69a413a16fd13b025_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_45feeb76dd8041e69a413a16fd13b025(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_45feeb76dd8041e69a413a16fd13b025_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_nnz_count#19693 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19622_new#19648_alt#19689, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G, ###D_reached#19622_new#19648_nnz_count#19693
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
    Finch.@finch_kernel function kernel_c57658edf7704eee851614b8ec6218b1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_c57658edf7704eee851614b8ec6218b1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_c57658edf7704eee851614b8ec6218b1_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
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
# arguments: ###D_reached#19622_new#19648_stored#19702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_stored#19703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_size#19704 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_size#19705 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_use_dense#19694 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19622_new#19648_to_sparse#19706 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_to_sparse#19706, ###D_reached#19622_new#19648_use_dense#19694, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c0533f16804145518e389877a5d5f3de_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v4,v19,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_c0533f16804145518e389877a5d5f3de(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_c0533f16804145518e389877a5d5f3de_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_use_dense#19694 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_use_dense#19694, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_c96cf873e8e54c48ae2f5dbf89f78ed2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_c96cf873e8e54c48ae2f5dbf89f78ed2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_c96cf873e8e54c48ae2f5dbf89f78ed2_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, v16)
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
# arguments: #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_use_dense#19694 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_use_dense#19694, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_b2322cd058ea4d63a49381ab9caf2f3e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_b2322cd058ea4d63a49381ab9caf2f3e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_b2322cd058ea4d63a49381ab9caf2f3e_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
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
# arguments: ###D_reached#19622_new#19648_use_dense#19694 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_c92b6b293baf411b81c0022ddd6aa6c5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_c92b6b293baf411b81c0022ddd6aa6c5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_c92b6b293baf411b81c0022ddd6aa6c5_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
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
# arguments: ###active#19641_alt#19672_size#19710 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19641_alt#19672_stored#19711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19712 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_size#19708 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_size#19709 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_est#19714 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_use_dense#19707 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_use_dense#19707, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7b3631624e634a8093e3d86fc2d7645a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v10,v3,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_7b3631624e634a8093e3d86fc2d7645a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_7b3631624e634a8093e3d86fc2d7645a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_nnz_count#19693 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19622_new#19648_alt#19689, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G, ###D_reached#19622_new#19648_nnz_count#19693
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
    Finch.@finch_kernel function kernel_f97e172b70144d938eff8b5ea15c02f8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_f97e172b70144d938eff8b5ea15c02f8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_f97e172b70144d938eff8b5ea15c02f8_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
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
# arguments: ###D_reached#19622_new#19648_stored#19715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_stored#19716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_size#19717 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_size#19718 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_use_dense#19707 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19622_new#19648_to_sparse#19719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_to_sparse#19719, ###D_reached#19622_new#19648_use_dense#19707, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
# reuses kernel_c0533f16804145518e389877a5d5f3de

# block kernel 14
# arguments: ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_use_dense#19707 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_use_dense#19707, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
# reuses kernel_c96cf873e8e54c48ae2f5dbf89f78ed2

# block kernel 15
# arguments: ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_use_dense#19707 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_use_dense#19707, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_0f2e913005894e1cbb5f7b56f9f1774d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_0f2e913005894e1cbb5f7b56f9f1774d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_0f2e913005894e1cbb5f7b56f9f1774d_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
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
# arguments: ###D_reached#19622_new#19648_use_dense#19707 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
# reuses kernel_c92b6b293baf411b81c0022ddd6aa6c5

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_d8367753466946dda4c2e7851d0d7000_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_d8367753466946dda4c2e7851d0d7000(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_d8367753466946dda4c2e7851d0d7000_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: ###D_reached#19622_new#19648_stored#19680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_stored#19681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_size#19678 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19641_size#19679 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_est#19682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2abbd4685a83419ab90993111af74ef2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_2abbd4685a83419ab90993111af74ef2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_2abbd4685a83419ab90993111af74ef2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_nnz_count#19676 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G, ##active#19641_nnz_count#19676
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
    Finch.@finch_kernel function kernel_1b6647629be54ea69d8d8ae402520dd3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_1b6647629be54ea69d8d8ae402520dd3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_1b6647629be54ea69d8d8ae402520dd3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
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
# arguments: ##active#19641_stored#19683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_stored#19684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_size#19685 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19641_size#19686 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19641_to_sparse#19687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_to_sparse#19687, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_dd413be351554c99994f49b7ef04fede_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v8,v20,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_dd413be351554c99994f49b7ef04fede(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_dd413be351554c99994f49b7ef04fede_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 21
# arguments: #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_a269e137e2f64746a68fabfcc06357ca_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_a269e137e2f64746a68fabfcc06357ca(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_a269e137e2f64746a68fabfcc06357ca_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17)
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
# arguments: ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_7c3f5b2bab80479fb77b8e395c71f4a8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_7c3f5b2bab80479fb77b8e395c71f4a8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_7c3f5b2bab80479fb77b8e395c71f4a8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_1a91b5b5a7a540e5a3f8d8f59dd48665_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_1a91b5b5a7a540e5a3f8d8f59dd48665(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_1a91b5b5a7a540e5a3f8d8f59dd48665_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: ###D_reached#19622_new#19648_stored#19680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_stored#19681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_size#19678 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19641_size#19679 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_est#19682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
# reuses kernel_2abbd4685a83419ab90993111af74ef2

# block kernel 25
# arguments: ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_nnz_count#19676 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G, ##active#19641_nnz_count#19676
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
    Finch.@finch_kernel function kernel_0cbf96c104824507a8067e19d4d77f88_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_0cbf96c104824507a8067e19d4d77f88(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_0cbf96c104824507a8067e19d4d77f88_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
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
# arguments: ##active#19641_stored#19683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_stored#19684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19641_size#19685 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19641_size#19686 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19641_to_sparse#19687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_to_sparse#19687, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
# reuses kernel_dd413be351554c99994f49b7ef04fede

# block kernel 27
# arguments: #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
# reuses kernel_a269e137e2f64746a68fabfcc06357ca

# block kernel 28
# arguments: ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_6b3386993dbb4813af76ccc3a4edfab9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_6b3386993dbb4813af76ccc3a4edfab9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_6b3386993dbb4813af76ccc3a4edfab9_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
# arguments: ##active#19641_use_dense#19677 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_in_dense#19675 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_in_dense#19675, ##active#19641_use_dense#19677, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_02bd5b3433cc423cba04cbaa1158eb8f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_02bd5b3433cc423cba04cbaa1158eb8f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_02bd5b3433cc423cba04cbaa1158eb8f_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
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
# arguments: #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_in_dense#19675 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19649 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_in_dense#19675, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #changed#19649, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_313b5fc03906460f9d548361795314f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_313b5fc03906460f9d548361795314f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_313b5fc03906460f9d548361795314f6_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19608_prev#19640 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_in_dense#19675 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19649 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_bucket#19608_prev#19640, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_in_dense#19675, #G_stored#19700, #G_stored#19713, #active#19641, #bucket#19618, #changed#19649, #delta#19606, #hi#19621, #lo#19620, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_c4547a6eafb74767904083124e05e6ab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_c4547a6eafb74767904083124e05e6ab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_c4547a6eafb74767904083124e05e6ab_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##active#19641_in_dense#19675 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_in_alt#19688 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_dense#19692, ##D_reached#19622_new#19648, ##active#19641_alt#19672, ##active#19641_in_alt#19688, #G_stored#19700, #G_stored#19713, #bucket#19618, #delta#19606, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_69f75af26aa043b29d41a449ff9ea7e8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_69f75af26aa043b29d41a449ff9ea7e8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_69f75af26aa043b29d41a449ff9ea7e8_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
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
# arguments: ###D_reached#19622_new#19648_in_dense#19692 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_in_alt#19720 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ###D_reached#19622_new#19648_in_alt#19720, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #bucket#19618, #delta#19606, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_1c375ce29c8c4cc4b147c1dd4691c85d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_1c375ce29c8c4cc4b147c1dd4691c85d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_1c375ce29c8c4cc4b147c1dd4691c85d_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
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
# arguments: ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19622_new#19648_nnz_count#19693 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19622_new#19648_alt#19689, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #bucket#19618, #delta#19606, #start#19607, D, G, ###D_reached#19622_new#19648_nnz_count#19693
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
    Finch.@finch_kernel function kernel_ceda633471864a9c95a3f1494c605d8b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_ceda633471864a9c95a3f1494c605d8b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_ceda633471864a9c95a3f1494c605d8b_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 35
# arguments: #bucket#19618 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19622_new#19648_alt#19689 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19622_new#19648 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19641_alt#19672 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#19619 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19622_new#19648_alt#19689, ##D_reached#19622_new#19648, ##active#19641_alt#19672, #G_stored#19700, #G_stored#19713, #bucket#19618, #condition#19625, #delta#19606, #start#19607, D, G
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
    Finch.@finch_kernel function kernel_9e43638207614f2e987ed87b360d1775_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_9e43638207614f2e987ed87b360d1775(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_9e43638207614f2e987ed87b360d1775_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13)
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
# arguments: #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19609 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19610 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_bucket#19608, #G_H#19614, #G_L#19611, #delta#19606, #init_arg#19609, #init_arg#19610, #start#19607, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_db7407b9993f4934a22c49e7940e8261_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= Inf
        v8 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v1[v20,v19]
                    if !isequal(ifelse(!((v0[] <= v21)),v21,Inf),Inf)
                        v7[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v21)),v21,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v21),v21,Inf),Inf)
                        v8[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v21),v21,Inf)
                    end
                end
            end
        end
        return v2,v8,v7,v0,v3,v4,v5,v6
    end
end)

function kernel_db7407b9993f4934a22c49e7940e8261(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_results = kernel_db7407b9993f4934a22c49e7940e8261_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: #D_bucket#19608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19630 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19627 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19636 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19608, #D_reached#19630, #G_H#19614, #G_L#19611, #bucket#19626, #condition#19636, #delta#19606, #start#19607, D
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
    Finch.@finch_kernel function kernel_8f6519dcacf34e8f8f8e19071706d285_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

function kernel_8f6519dcacf34e8f8f8e19071706d285(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_8f6519dcacf34e8f8f8e19071706d285_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 38
# arguments: #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19657 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19643_in_dense#19724 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19643_nnz_count#19725 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_in_dense#19724, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #changed#19657, #delta#19606, #hi#19629, #lo#19628, #start#19607, D, ##active#19643_nnz_count#19725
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
    Finch.@finch_kernel function kernel_fb3b95b483e546218c028620dd9260c1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

function kernel_fb3b95b483e546218c028620dd9260c1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_fb3b95b483e546218c028620dd9260c1_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20)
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
# arguments: ##active#19643_stored#19746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_stored#19747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_size#19748 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_size#19744 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_size#19745 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_est#19750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_use_dense#19743 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_use_dense#19743, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{Inf, Float64}(Inf)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a35401dc0d314ac68939753040330c5a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v21[] := (v20[] > (0.04 * (v4[] * v5[])))
        return v6,v21,v7,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_a35401dc0d314ac68939753040330c5a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_a35401dc0d314ac68939753040330c5a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 40
# arguments: #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_nnz_count#19742 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19630_new#19656_alt#19738, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D, ###D_reached#19630_new#19656_nnz_count#19742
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
    Finch.@finch_kernel function kernel_828aeda0134942d5ade330b33ffaf44b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_828aeda0134942d5ade330b33ffaf44b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_828aeda0134942d5ade330b33ffaf44b_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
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
# arguments: ###D_reached#19630_new#19656_stored#19751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_stored#19752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_size#19753 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_size#19754 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_use_dense#19743 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19630_new#19656_to_sparse#19755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_to_sparse#19755, ###D_reached#19630_new#19656_use_dense#19743, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{Inf, Float64}(Inf)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3e55c3fc7bd64ce4a3a70a7b079864e5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v20,v19,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_3e55c3fc7bd64ce4a3a70a7b079864e5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_3e55c3fc7bd64ce4a3a70a7b079864e5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_use_dense#19743 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_use_dense#19743, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_272b04c7d8114a3c91c80951ecfa087d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_272b04c7d8114a3c91c80951ecfa087d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_272b04c7d8114a3c91c80951ecfa087d_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
# arguments: #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_use_dense#19743 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_use_dense#19743, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_6277d4a60ed345938035f8c9451c2edc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_6277d4a60ed345938035f8c9451c2edc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_6277d4a60ed345938035f8c9451c2edc_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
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
# arguments: ###D_reached#19630_new#19656_use_dense#19743 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_ebb716043536430295e865bc6b939d94_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_ebb716043536430295e865bc6b939d94(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_ebb716043536430295e865bc6b939d94_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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
# arguments: ###active#19643_alt#19721_size#19759 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19643_alt#19721_stored#19760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_size#19761 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_size#19757 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_size#19758 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_est#19763 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_use_dense#19756 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_use_dense#19756, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{Inf, Float64}(Inf)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0580b1f841994bedb3f08e98d9e3d25d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v21[] := (v20[] > (0.04 * (v4[] * v5[])))
        return v6,v21,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_0580b1f841994bedb3f08e98d9e3d25d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_0580b1f841994bedb3f08e98d9e3d25d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_nnz_count#19742 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19630_new#19656_alt#19738, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D, ###D_reached#19630_new#19656_nnz_count#19742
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
    Finch.@finch_kernel function kernel_7f1cdd82a4924b56a27f32a72bc49686_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_7f1cdd82a4924b56a27f32a72bc49686(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_7f1cdd82a4924b56a27f32a72bc49686_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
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
# arguments: ###D_reached#19630_new#19656_stored#19764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_stored#19765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_size#19766 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_size#19767 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_use_dense#19756 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19630_new#19656_to_sparse#19768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_to_sparse#19768, ###D_reached#19630_new#19656_use_dense#19756, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
# reuses kernel_3e55c3fc7bd64ce4a3a70a7b079864e5

# block kernel 48
# arguments: ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_use_dense#19756 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_use_dense#19756, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
# reuses kernel_272b04c7d8114a3c91c80951ecfa087d

# block kernel 49
# arguments: ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_use_dense#19756 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_use_dense#19756, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_daa168c7a5394f5ca74736c5491e8eb8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_daa168c7a5394f5ca74736c5491e8eb8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_daa168c7a5394f5ca74736c5491e8eb8_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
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
# arguments: ###D_reached#19630_new#19656_use_dense#19756 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
# reuses kernel_ebb716043536430295e865bc6b939d94

# block kernel 51
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_e6cda479c83a44ab8addd7af301dd25c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_e6cda479c83a44ab8addd7af301dd25c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_e6cda479c83a44ab8addd7af301dd25c_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: ###D_reached#19630_new#19656_stored#19729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_stored#19730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_size#19727 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19643_size#19728 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_est#19731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{Inf, Float64}(Inf)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6ed220aab6d0419b863aea5465d84d6b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v21,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_6ed220aab6d0419b863aea5465d84d6b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_6ed220aab6d0419b863aea5465d84d6b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 53
# arguments: ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_nnz_count#19725 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D, ##active#19643_nnz_count#19725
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
    Finch.@finch_kernel function kernel_ee4856be59084775a19e63e6040fa447_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_ee4856be59084775a19e63e6040fa447(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_ee4856be59084775a19e63e6040fa447_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##active#19643_stored#19732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_stored#19733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_size#19734 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19643_size#19735 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19643_to_sparse#19736 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_to_sparse#19736, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{Inf, Float64}(Inf)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5ee4d5e8cd5348fdb46d786f7e1eae2f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v7,v8,v9,v10,v21,v20,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_5ee4d5e8cd5348fdb46d786f7e1eae2f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_5ee4d5e8cd5348fdb46d786f7e1eae2f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 55
# arguments: #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_b2a086d6de8a483cafd79055276588ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_b2a086d6de8a483cafd79055276588ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_b2a086d6de8a483cafd79055276588ce_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18)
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
# arguments: ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_077df69837d34f1a9edbb1a2806e6b31_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_077df69837d34f1a9edbb1a2806e6b31(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_077df69837d34f1a9edbb1a2806e6b31_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_696bbf386c654a19b215f46fdc2f4ced_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_696bbf386c654a19b215f46fdc2f4ced(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_696bbf386c654a19b215f46fdc2f4ced_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: ###D_reached#19630_new#19656_stored#19729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_stored#19730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_size#19727 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19643_size#19728 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_est#19731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
# reuses kernel_6ed220aab6d0419b863aea5465d84d6b

# block kernel 59
# arguments: ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_nnz_count#19725 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D, ##active#19643_nnz_count#19725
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
    Finch.@finch_kernel function kernel_9589bf7cdea2467a9e050707374c5579_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_9589bf7cdea2467a9e050707374c5579(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_9589bf7cdea2467a9e050707374c5579_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##active#19643_stored#19732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_stored#19733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_size#19734 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19643_size#19735 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19643_to_sparse#19736 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_to_sparse#19736, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
# reuses kernel_5ee4d5e8cd5348fdb46d786f7e1eae2f

# block kernel 61
# arguments: #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
# reuses kernel_b2a086d6de8a483cafd79055276588ce

# block kernel 62
# arguments: ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_69a63161dc334f32bc4e0096e3d9d512_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_69a63161dc334f32bc4e0096e3d9d512(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_69a63161dc334f32bc4e0096e3d9d512_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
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
# arguments: ##active#19643_use_dense#19726 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_in_dense#19724 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_in_dense#19724, ##active#19643_use_dense#19726, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_15a334f584584f598f50eb1c167a9990_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_15a334f584584f598f50eb1c167a9990(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_15a334f584584f598f50eb1c167a9990_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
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
# arguments: #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_in_dense#19724 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#19657 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_in_dense#19724, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #changed#19657, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_902ef1917a674640af5dc5a6b9db90ec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_902ef1917a674640af5dc5a6b9db90ec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_902ef1917a674640af5dc5a6b9db90ec_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
# arguments: ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19608_prev#19642 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_in_dense#19724 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#19657 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_bucket#19608_prev#19642, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_in_dense#19724, #G_H#19614, #G_L#19611, #active#19643, #bucket#19626, #changed#19657, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_d9667f3cbe69458099aa1066364542d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_d9667f3cbe69458099aa1066364542d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_d9667f3cbe69458099aa1066364542d7_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
# arguments: ##active#19643_in_dense#19724 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19643_in_alt#19737 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_dense#19741, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, ##active#19643_in_alt#19737, #G_H#19614, #G_L#19611, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_57ef6a13703d4c4f85a65cc2a770feab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_57ef6a13703d4c4f85a65cc2a770feab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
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
    glam_results = kernel_57ef6a13703d4c4f85a65cc2a770feab_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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
# arguments: ###D_reached#19630_new#19656_in_dense#19741 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_in_alt#19769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ###D_reached#19630_new#19656_in_alt#19769, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D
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
    Finch.@finch_kernel function kernel_ec70bf3366944dc5890132e295e4e2be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_ec70bf3366944dc5890132e295e4e2be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_ec70bf3366944dc5890132e295e4e2be_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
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
# arguments: ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19630_new#19656_nnz_count#19742 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19630_new#19656_alt#19738, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #bucket#19626, #delta#19606, #hi#19629, #lo#19628, #start#19607, D, ###D_reached#19630_new#19656_nnz_count#19742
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
    Finch.@finch_kernel function kernel_f663d455d9684ac3914797b365f23a22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_f663d455d9684ac3914797b365f23a22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_f663d455d9684ac3914797b365f23a22_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19626 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19607 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19630_new#19656_alt#19738 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19630_new#19656 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19611_stored#19749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19611_stored#19762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19643_alt#19721 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19611 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19608 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#19633 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#19627 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19636 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19630_new#19656_alt#19738, ##D_reached#19630_new#19656, ##G_L#19611_stored#19749, ##G_L#19611_stored#19762, ##active#19643_alt#19721, #G_H#19614, #G_L#19611, #bucket#19626, #condition#19636, #delta#19606, #start#19607, D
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
    Finch.@finch_kernel function kernel_c239566450cd41d1926f0cdf7fa35eac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_c239566450cd41d1926f0cdf7fa35eac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_c239566450cd41d1926f0cdf7fa35eac_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_nnz_count#19774 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#19646, #active#19647, D, D_new, G, ##active#19647_nnz_count#19774
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_9b32bc34ca584b6d8ea44067726017ef_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v3 .= Inf
        v5 .= 0
        v4 .= Inf
        for v16 = 1:v6
            for v17 = 1:v7
                let v18 = v0[v17,v16]
                    v3[v17,v16] <<Finch.initwrite(Inf)>>= v18
                    v5[] += !isequal(v18,Inf)
                    v4[v17,v16] <<Finch.initwrite(Inf)>>= v18
                end
            end
        end
        return v4,v3,v0,v1,v2,v5
    end
end)

function kernel_9b32bc34ca584b6d8ea44067726017ef(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_9b32bc34ca584b6d8ea44067726017ef_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6, v7)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 71
# arguments: #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#19664, #D_prev#19646, #active#19647, #changed#19665, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_38fe92ecf5df4159909d8e075c4f2ea8_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_38fe92ecf5df4159909d8e075c4f2ea8(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_38fe92ecf5df4159909d8e075c4f2ea8_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 72
# arguments: ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19665 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_in_dense#19773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19647_alt#19770, ##active#19647_in_dense#19773, #D_new_new#19664, #D_prev#19646, #active#19647, #changed#19665, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_215d9c19a01e412bb49942f02969c626_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_215d9c19a01e412bb49942f02969c626(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_215d9c19a01e412bb49942f02969c626_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 73
# arguments: ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_in_dense#19773 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19665 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_in_dense#19773, #D_new_new#19664, #D_prev#19646, #active#19647, #changed#19665, D, G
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
    Finch.@finch_kernel function kernel_de36d8160d1f4f48a361c6daa6ce2c74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_de36d8160d1f4f48a361c6daa6ce2c74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_de36d8160d1f4f48a361c6daa6ce2c74_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 74
# arguments: ##active#19647_stored#19797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_stored#19798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19799 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_size#19795 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_size#19796 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_est#19801 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_use_dense#19794 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_use_dense#19794, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c5c855b3c2c6467a82cc454642ac6c51_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v3,v10,v11,v12,v13
    end
end)

function kernel_c5c855b3c2c6467a82cc454642ac6c51(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_c5c855b3c2c6467a82cc454642ac6c51_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 75
# arguments: #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_nnz_count#19793 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19664_alt#19789, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G, ##D_new_new#19664_nnz_count#19793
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
    Finch.@finch_kernel function kernel_ecee008c34694a4fb1fb9381e1b383d2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_ecee008c34694a4fb1fb9381e1b383d2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_ecee008c34694a4fb1fb9381e1b383d2_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 76
# arguments: ##D_new_new#19664_stored#19802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_stored#19803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_size#19804 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_size#19805 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_use_dense#19794 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19664_to_sparse#19806 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_to_sparse#19806, ##D_new_new#19664_use_dense#19794, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_28f972ca7f6043d0a4ac2c2f27a99e66_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v4,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_28f972ca7f6043d0a4ac2c2f27a99e66(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_28f972ca7f6043d0a4ac2c2f27a99e66_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 77
# arguments: #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_use_dense#19794 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_use_dense#19794, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_d98ef170aaee41739b9894c7304f0563_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_d98ef170aaee41739b9894c7304f0563(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_d98ef170aaee41739b9894c7304f0563_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 78
# arguments: #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_use_dense#19794 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_use_dense#19794, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_abf89149196348bc8bba636b2bf2b85b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_abf89149196348bc8bba636b2bf2b85b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_abf89149196348bc8bba636b2bf2b85b_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 79
# arguments: ##D_new_new#19664_use_dense#19794 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_73cf4b3737bf4e078dcc0c2840bec003_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_73cf4b3737bf4e078dcc0c2840bec003(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_73cf4b3737bf4e078dcc0c2840bec003_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 80
# arguments: ###active#19647_alt#19770_size#19810 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19647_alt#19770_stored#19811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19812 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_size#19808 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_size#19809 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_est#19814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_use_dense#19807 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_use_dense#19807, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_cf3d62ca72e94fcdbf0f9b166e81f721_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13
    end
end)

function kernel_cf3d62ca72e94fcdbf0f9b166e81f721(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_cf3d62ca72e94fcdbf0f9b166e81f721_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 81
# arguments: ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_nnz_count#19793 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19664_alt#19789, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G, ##D_new_new#19664_nnz_count#19793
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
    Finch.@finch_kernel function kernel_af5ab75454b742469dcd73a5647a4095_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_af5ab75454b742469dcd73a5647a4095(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_af5ab75454b742469dcd73a5647a4095_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 82
# arguments: ##D_new_new#19664_stored#19815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_stored#19816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_size#19817 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_size#19818 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_use_dense#19807 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19664_to_sparse#19819 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_to_sparse#19819, ##D_new_new#19664_use_dense#19807, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
# reuses kernel_28f972ca7f6043d0a4ac2c2f27a99e66

# block kernel 83
# arguments: #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_use_dense#19807 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_use_dense#19807, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
# reuses kernel_d98ef170aaee41739b9894c7304f0563

# block kernel 84
# arguments: ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_use_dense#19807 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_use_dense#19807, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_0d7e7ac063ff41789a52b845a702b37f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_0d7e7ac063ff41789a52b845a702b37f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_0d7e7ac063ff41789a52b845a702b37f_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 85
# arguments: ##D_new_new#19664_use_dense#19807 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
# reuses kernel_73cf4b3737bf4e078dcc0c2840bec003

# block kernel 86
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_6b3eea50c56c45fe914cbc8db76b9347_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_6b3eea50c56c45fe914cbc8db76b9347(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_6b3eea50c56c45fe914cbc8db76b9347_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 87
# arguments: #D_stored#19778 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19779 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_stored#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_stored#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_size#19776 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19647_size#19777 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_est#19782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_23e81364448749e6b7fee7af0313cf24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min((v0[] * v1[]),(v2[] * v3[])),(v4[] * v5[]))
        v17[] := (v16[] > (0.04 * (v4[] * v5[])))
        return v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_23e81364448749e6b7fee7af0313cf24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_23e81364448749e6b7fee7af0313cf24_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 88
# arguments: #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_nnz_count#19774 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G, ##active#19647_nnz_count#19774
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
    Finch.@finch_kernel function kernel_1e795cf2c94745a88f6eb70365ba5d8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_1e795cf2c94745a88f6eb70365ba5d8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_1e795cf2c94745a88f6eb70365ba5d8d_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 89
# arguments: ##active#19647_stored#19783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_stored#19784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_size#19785 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19647_size#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_to_sparse#19787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_to_sparse#19787, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_43fd694a5ec54ebea52de2927d698ca9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_43fd694a5ec54ebea52de2927d698ca9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_43fd694a5ec54ebea52de2927d698ca9_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 90
# arguments: #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_50fa8cbff6d44d2fb99b77a635bf75ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_50fa8cbff6d44d2fb99b77a635bf75ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_50fa8cbff6d44d2fb99b77a635bf75ce_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 91
# arguments: #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_41ccca1edcb74f10b94d28b8c94d90ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_41ccca1edcb74f10b94d28b8c94d90ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_41ccca1edcb74f10b94d28b8c94d90ff_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_e66ff356f1a14f2c8f1e18f88cbd8e71_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_e66ff356f1a14f2c8f1e18f88cbd8e71(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_e66ff356f1a14f2c8f1e18f88cbd8e71_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: #D_stored#19778 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19779 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_stored#19780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19664_stored#19781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_size#19776 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19647_size#19777 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_est#19782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
# reuses kernel_23e81364448749e6b7fee7af0313cf24

# block kernel 94
# arguments: ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_nnz_count#19774 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G, ##active#19647_nnz_count#19774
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
    Finch.@finch_kernel function kernel_50075fbc754a478587e526b54c075a93_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_50075fbc754a478587e526b54c075a93(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_50075fbc754a478587e526b54c075a93_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 95
# arguments: ##active#19647_stored#19783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_stored#19784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19647_size#19785 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19647_size#19786 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_to_sparse#19787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_to_sparse#19787, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
# reuses kernel_43fd694a5ec54ebea52de2927d698ca9

# block kernel 96
# arguments: #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
# reuses kernel_50fa8cbff6d44d2fb99b77a635bf75ce

# block kernel 97
# arguments: ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_091f710019ba41ebaabd295d343d848a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_091f710019ba41ebaabd295d343d848a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_091f710019ba41ebaabd295d343d848a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 98
# arguments: ##active#19647_use_dense#19775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_in_dense#19773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_in_dense#19773, ##active#19647_use_dense#19775, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, D, G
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
    Finch.@finch_kernel function kernel_e4e8e7172f0146b9948ea7e587ecc309_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_e4e8e7172f0146b9948ea7e587ecc309(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_e4e8e7172f0146b9948ea7e587ecc309_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_in_dense#19773 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_in_dense#19773, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, #changed#19665, D, G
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
    Finch.@finch_kernel function kernel_18f1a2354e284a8686c8d05d42c38167_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_18f1a2354e284a8686c8d05d42c38167(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_18f1a2354e284a8686c8d05d42c38167_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 100
# arguments: ##active#19647_alt#19770 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19646 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_alt#19789 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19647_in_dense#19773 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19647 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_alt#19789, ##D_new_new#19664_in_dense#19792, ##active#19647_alt#19770, ##active#19647_in_dense#19773, #D_new_new#19664, #D_prev#19646, #G_stored#19800, #G_stored#19813, #active#19647, #changed#19665, D, G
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
    Finch.@finch_kernel function kernel_be9270ae339c43348facf0de667a1cde_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_be9270ae339c43348facf0de667a1cde(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_be9270ae339c43348facf0de667a1cde_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 101
# arguments: ##active#19647_in_dense#19773 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19647_in_alt#19788 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_in_dense#19792, ##active#19647_in_alt#19788, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3cdcd8d2af8a483fafe743ec4df29bec_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_3cdcd8d2af8a483fafe743ec4df29bec(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_3cdcd8d2af8a483fafe743ec4df29bec_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 102
# arguments: ##D_new_new#19664_in_dense#19792 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19664_in_alt#19820 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19664_in_alt#19820, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3bfd96c7dc7743dbb2448054f132a234_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_3bfd96c7dc7743dbb2448054f132a234(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_3bfd96c7dc7743dbb2448054f132a234_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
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
    local nS0, nG0, D_new, D, _ok_19638, _condition_19639, _delta_19606, _start_19607, _init_arg_19609, _init_arg_19610, _D_bucket_19608, _ok_19617, _condition_19637, _D_reached_19622, _bucket_19618, _remaining_19619, _condition_19625, _init_arg_19650, _init_arg_19651, _active_19641, __active_19641_nnz_count_19676, _init_arg_19654, _init_arg_19655, __D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, _init_arg_19673, _init_arg_19674, __active_19641_alt_19672, _init_arg_19690, _init_arg_19691, ___D_reached_19622_new_19648_alt_19689, _G_stored_19700, _G_stored_19713, _lo_19620, _hi_19621, __D_bucket_19608_prev_19640, _changed_19649, __active_19641_in_dense_19675, ___D_reached_19622_new_19648_in_dense_19692, ___D_reached_19622_new_19648_size_19695, ___D_reached_19622_new_19648_size_19696, __active_19641_stored_19697, __active_19641_stored_19698, _G_size_19699, ___D_reached_19622_new_19648_est_19701, ___D_reached_19622_new_19648_use_dense_19694, ___D_reached_19622_new_19648_stored_19702, ___D_reached_19622_new_19648_stored_19703, ___D_reached_19622_new_19648_size_19704, ___D_reached_19622_new_19648_size_19705, ___D_reached_19622_new_19648_to_sparse_19706, ___D_reached_19622_new_19648_size_19708, ___D_reached_19622_new_19648_size_19709, ___active_19641_alt_19672_size_19710, ___active_19641_alt_19672_stored_19711, _G_size_19712, ___D_reached_19622_new_19648_est_19714, ___D_reached_19622_new_19648_use_dense_19707, ___D_reached_19622_new_19648_stored_19715, ___D_reached_19622_new_19648_stored_19716, ___D_reached_19622_new_19648_size_19717, ___D_reached_19622_new_19648_size_19718, ___D_reached_19622_new_19648_to_sparse_19719, __active_19641_size_19678, __active_19641_size_19679, ___D_reached_19622_new_19648_stored_19680, ___D_reached_19622_new_19648_stored_19681, __active_19641_est_19682, __active_19641_use_dense_19677, __active_19641_stored_19683, __active_19641_stored_19684, __active_19641_size_19685, __active_19641_size_19686, __active_19641_to_sparse_19687, __active_19641_in_alt_19688, ___D_reached_19622_new_19648_in_alt_19720, _G_L_19611, _G_H_19614, _D_reached_19630, _bucket_19626, _remaining_19627, _condition_19636, _init_arg_19658, _init_arg_19659, _active_19643, __active_19643_nnz_count_19725, _init_arg_19662, _init_arg_19663, __D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, _init_arg_19722, _init_arg_19723, __active_19643_alt_19721, _init_arg_19739, _init_arg_19740, ___D_reached_19630_new_19656_alt_19738, __G_L_19611_stored_19749, __G_L_19611_stored_19762, _lo_19628, _hi_19629, __D_bucket_19608_prev_19642, _changed_19657, __active_19643_in_dense_19724, ___D_reached_19630_new_19656_in_dense_19741, ___D_reached_19630_new_19656_size_19744, ___D_reached_19630_new_19656_size_19745, __active_19643_stored_19746, __active_19643_stored_19747, __G_L_19611_size_19748, ___D_reached_19630_new_19656_est_19750, ___D_reached_19630_new_19656_use_dense_19743, ___D_reached_19630_new_19656_stored_19751, ___D_reached_19630_new_19656_stored_19752, ___D_reached_19630_new_19656_size_19753, ___D_reached_19630_new_19656_size_19754, ___D_reached_19630_new_19656_to_sparse_19755, ___D_reached_19630_new_19656_size_19757, ___D_reached_19630_new_19656_size_19758, ___active_19643_alt_19721_size_19759, ___active_19643_alt_19721_stored_19760, __G_L_19611_size_19761, ___D_reached_19630_new_19656_est_19763, ___D_reached_19630_new_19656_use_dense_19756, ___D_reached_19630_new_19656_stored_19764, ___D_reached_19630_new_19656_stored_19765, ___D_reached_19630_new_19656_size_19766, ___D_reached_19630_new_19656_size_19767, ___D_reached_19630_new_19656_to_sparse_19768, __active_19643_size_19727, __active_19643_size_19728, ___D_reached_19630_new_19656_stored_19729, ___D_reached_19630_new_19656_stored_19730, __active_19643_est_19731, __active_19643_use_dense_19726, __active_19643_stored_19732, __active_19643_stored_19733, __active_19643_size_19734, __active_19643_size_19735, __active_19643_to_sparse_19736, __active_19643_in_alt_19737, ___D_reached_19630_new_19656_in_alt_19769, _D_reached_heavy_19633, _active_19647, _D_prev_19646, __active_19647_nnz_count_19774, _init_arg_19670, _init_arg_19671, _D_new_new_19664, __D_new_new_19664_nnz_count_19793, _changed_19665, _init_arg_19771, _init_arg_19772, __active_19647_alt_19770, __active_19647_in_dense_19773, _init_arg_19790, _init_arg_19791, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, _G_stored_19800, _G_stored_19813, __D_new_new_19664_size_19795, __D_new_new_19664_size_19796, __active_19647_stored_19797, __active_19647_stored_19798, _G_size_19799, __D_new_new_19664_est_19801, __D_new_new_19664_use_dense_19794, __D_new_new_19664_stored_19802, __D_new_new_19664_stored_19803, __D_new_new_19664_size_19804, __D_new_new_19664_size_19805, __D_new_new_19664_to_sparse_19806, __D_new_new_19664_size_19808, __D_new_new_19664_size_19809, ___active_19647_alt_19770_size_19810, ___active_19647_alt_19770_stored_19811, _G_size_19812, __D_new_new_19664_est_19814, __D_new_new_19664_use_dense_19807, __D_new_new_19664_stored_19815, __D_new_new_19664_stored_19816, __D_new_new_19664_size_19817, __D_new_new_19664_size_19818, __D_new_new_19664_to_sparse_19819, __active_19647_size_19776, __active_19647_size_19777, _D_stored_19778, _D_stored_19779, __D_new_new_19664_stored_19780, __D_new_new_19664_stored_19781, __active_19647_est_19782, __active_19647_use_dense_19775, __active_19647_stored_19783, __active_19647_stored_19784, __active_19647_size_19785, __active_19647_size_19786, __active_19647_to_sparse_19787, __active_19647_in_alt_19788, __D_new_new_19664_in_alt_19820
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_19638 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_19639 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_19639, D, D_new, G, ) = kernel_d7ae3e6f808d406181091393a588f179(S, G, D_new, D, _ok_19638, _condition_19639, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_19638 = glam_release!(_ok_19638, glam_args)
    if _condition_19639[]
        _condition_19639 = glam_release!(_condition_19639, glam_args)
        _delta_19606 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_19607 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_delta_19606, _start_19607, D, G, ) = kernel_7b0aefef399f4f79ba00d64a0e40f1af(D, G, _delta_19606, _start_19607, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _init_arg_19609 = glam_size(D, 0)
        _init_arg_19610 = glam_size(D, 1)
        _D_bucket_19608 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19609[]) * Int(_init_arg_19610[]))), Int(_init_arg_19610[])), Int(_init_arg_19609[])))
        _ok_19617 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_19637 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_19608, _condition_19637, _delta_19606, _init_arg_19609, _init_arg_19610, _start_19607, D, G, ) = kernel_b8787523f83440a3beb6f1b27ef585b3(G, _delta_19606, _D_bucket_19608, _init_arg_19609, _init_arg_19610, _start_19607, D, _ok_19617, _condition_19637, finch_size(G, 0), finch_size(G, 1))
        _ok_19617 = glam_release!(_ok_19617, glam_args)
        if _condition_19637[]
            _condition_19637 = glam_release!(_condition_19637, glam_args)
            _D_reached_19622 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19609[]) * Int(_init_arg_19610[]))), Int(_init_arg_19610[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19609[]) + 1)), zeros(Bool, Int(_init_arg_19609[]) * Int(_init_arg_19610[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19609[])))
            _init_arg_19609 = glam_release!(_init_arg_19609, glam_args)
            _init_arg_19610 = glam_release!(_init_arg_19610, glam_args)
            _bucket_19618 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19619 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_19608, _D_reached_19622, _bucket_19618, _condition_19625, _delta_19606, _start_19607, D, G, ) = kernel_fcae567bd7c94f5eadf4cbce34ba3e4a(_D_bucket_19608, _D_reached_19622, _delta_19606, _start_19607, D, G, _bucket_19618, _remaining_19619, _condition_19625)
            _remaining_19619 = glam_release!(_remaining_19619, glam_args)
            _init_arg_19650 = glam_size(_D_bucket_19608, 0)
            _init_arg_19651 = glam_size(_D_bucket_19608, 1)
            _D_bucket_19608 = glam_release!(_D_bucket_19608, glam_args)
            _active_19641 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19650[]) * Int(_init_arg_19651[]))), Int(_init_arg_19651[])), Int(_init_arg_19650[])))
            _init_arg_19650 = glam_release!(_init_arg_19650, glam_args)
            _init_arg_19651 = glam_release!(_init_arg_19651, glam_args)
            __active_19641_nnz_count_19676 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19641_nnz_count_19676 = glam_release!(__active_19641_nnz_count_19676, glam_args)
            _init_arg_19654 = glam_size(_D_reached_19622, 0)
            _init_arg_19655 = glam_size(_D_reached_19622, 1)
            _D_reached_19622 = glam_release!(_D_reached_19622, glam_args)
            __D_reached_19622_new_19648 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19654[]) * Int(_init_arg_19655[]))), Int(_init_arg_19655[])), Int(_init_arg_19654[])))
            _init_arg_19654 = glam_release!(_init_arg_19654, glam_args)
            _init_arg_19655 = glam_release!(_init_arg_19655, glam_args)
            ___D_reached_19622_new_19648_nnz_count_19693 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19673 = glam_size(_active_19641, 0)
            _init_arg_19674 = glam_size(_active_19641, 1)
            _active_19641 = glam_release!(_active_19641, glam_args)
            __active_19641_alt_19672 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19673[]) * Int(_init_arg_19674[]))), Int(_init_arg_19674[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19673[]) + 1)), zeros(Bool, Int(_init_arg_19673[]) * Int(_init_arg_19674[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19673[])))
            _init_arg_19673 = glam_release!(_init_arg_19673, glam_args)
            _init_arg_19674 = glam_release!(_init_arg_19674, glam_args)
            _init_arg_19690 = glam_size(__D_reached_19622_new_19648, 0)
            _init_arg_19691 = glam_size(__D_reached_19622_new_19648, 1)
            ___D_reached_19622_new_19648_alt_19689 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19690[]) * Int(_init_arg_19691[]))), Int(_init_arg_19691[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19690[]) + 1)), zeros(Bool, Int(_init_arg_19690[]) * Int(_init_arg_19691[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19690[])))
            _init_arg_19690 = glam_release!(_init_arg_19690, glam_args)
            _init_arg_19691 = glam_release!(_init_arg_19691, glam_args)
            _G_stored_19700 = glam_dimension_size(G, 1)
            _G_stored_19713 = glam_dimension_size(G, 1)
            while _condition_19625[]
                _condition_19625 = glam_release!(_condition_19625, glam_args)
                _lo_19620 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19621 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_19641 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_19608_prev_19640 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_19649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19641_in_dense_19675 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_19622_new_19648_in_dense_19692 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19641_nnz_count_19676 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_in_dense_19675, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _changed_19649, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_nnz_count_19676, ) = kernel_1f0cb9246417402896950ec2f8800751(_start_19607, _bucket_19618, _delta_19606, D, ___D_reached_19622_new_19648_alt_19689, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, G, _lo_19620, _hi_19621, _active_19641, __D_bucket_19608_prev_19640, _changed_19649, __active_19641_in_dense_19675, ___D_reached_19622_new_19648_in_dense_19692, __active_19641_nnz_count_19676, finch_size(D, 0), finch_size(D, 1))
                while _changed_19649[]
                    _changed_19649 = glam_release!(_changed_19649, glam_args)
                    ___D_reached_19622_new_19648_in_dense_19692 = glam_release!(___D_reached_19622_new_19648_in_dense_19692, glam_args)
                    if __active_19641_in_dense_19675[]
                        __active_19641_in_dense_19675 = glam_release!(__active_19641_in_dense_19675, glam_args)
                        ___D_reached_19622_new_19648_size_19695 = glam_size(__D_reached_19622_new_19648, 0)
                        ___D_reached_19622_new_19648_size_19696 = glam_size(__D_reached_19622_new_19648, 1)
                        __active_19641_stored_19697 = glam_nnz(_active_19641, __active_19641_nnz_count_19676, 0)
                        __active_19641_stored_19698 = glam_nnz(_active_19641, __active_19641_nnz_count_19676, 1)
                        _G_size_19699 = glam_size(G, 0)
                        ___D_reached_19622_new_19648_est_19701 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19622_new_19648_use_dense_19694 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_use_dense_19694, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_45feeb76dd8041e69a413a16fd13b025(__active_19641_stored_19697, __active_19641_stored_19698, _G_size_19699, _G_stored_19700, ___D_reached_19622_new_19648_size_19695, ___D_reached_19622_new_19648_size_19696, ___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_est_19701, ___D_reached_19622_new_19648_use_dense_19694)
                        ___D_reached_19622_new_19648_est_19701 = glam_release!(___D_reached_19622_new_19648_est_19701, glam_args)
                        ___D_reached_19622_new_19648_size_19695 = glam_release!(___D_reached_19622_new_19648_size_19695, glam_args)
                        ___D_reached_19622_new_19648_size_19696 = glam_release!(___D_reached_19622_new_19648_size_19696, glam_args)
                        __active_19641_stored_19697 = glam_release!(__active_19641_stored_19697, glam_args)
                        __active_19641_stored_19698 = glam_release!(__active_19641_stored_19698, glam_args)
                        _G_size_19699 = glam_release!(_G_size_19699, glam_args)
                        if ___D_reached_19622_new_19648_use_dense_19694[]
                            ___D_reached_19622_new_19648_nnz_count_19693 = glam_release!(___D_reached_19622_new_19648_nnz_count_19693, glam_args)
                            __D_reached_19622_new_19648 = glam_release!(__D_reached_19622_new_19648, glam_args)
                            __D_reached_19622_new_19648 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19641, 0), finch_size(G, 1), ))
                            ___D_reached_19622_new_19648_nnz_count_19693 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_nnz_count_19693, ) = kernel_c57658edf7704eee851614b8ec6218b1(_active_19641, G, ___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, __D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, finch_size(_active_19641, 0), finch_size(_active_19641, 1), finch_size(G, 1))
                            ___D_reached_19622_new_19648_use_dense_19694 = glam_release!(___D_reached_19622_new_19648_use_dense_19694, glam_args)
                            ___D_reached_19622_new_19648_stored_19702 = glam_nnz(__D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, 0)
                            ___D_reached_19622_new_19648_stored_19703 = glam_nnz(__D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, 1)
                            ___D_reached_19622_new_19648_size_19704 = glam_size(__D_reached_19622_new_19648, 0)
                            ___D_reached_19622_new_19648_size_19705 = glam_size(__D_reached_19622_new_19648, 1)
                            ___D_reached_19622_new_19648_use_dense_19694 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19622_new_19648_to_sparse_19706 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_to_sparse_19706, ___D_reached_19622_new_19648_use_dense_19694, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_c0533f16804145518e389877a5d5f3de(___D_reached_19622_new_19648_stored_19702, ___D_reached_19622_new_19648_stored_19703, ___D_reached_19622_new_19648_size_19704, ___D_reached_19622_new_19648_size_19705, ___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_use_dense_19694, ___D_reached_19622_new_19648_to_sparse_19706)
                            ___D_reached_19622_new_19648_size_19704 = glam_release!(___D_reached_19622_new_19648_size_19704, glam_args)
                            ___D_reached_19622_new_19648_size_19705 = glam_release!(___D_reached_19622_new_19648_size_19705, glam_args)
                            ___D_reached_19622_new_19648_stored_19702 = glam_release!(___D_reached_19622_new_19648_stored_19702, glam_args)
                            ___D_reached_19622_new_19648_stored_19703 = glam_release!(___D_reached_19622_new_19648_stored_19703, glam_args)
                            if ___D_reached_19622_new_19648_to_sparse_19706[]
                                ___D_reached_19622_new_19648_to_sparse_19706 = glam_release!(___D_reached_19622_new_19648_to_sparse_19706, glam_args)
                                ___D_reached_19622_new_19648_alt_19689 = glam_release!(___D_reached_19622_new_19648_alt_19689, glam_args)
                                ___D_reached_19622_new_19648_alt_19689 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19622_new_19648, 0), finch_size(__D_reached_19622_new_19648, 1), ))
                                (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_use_dense_19694, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_c96cf873e8e54c48ae2f5dbf89f78ed2(__D_reached_19622_new_19648, ___D_reached_19622_new_19648_use_dense_19694, __D_bucket_19608_prev_19640, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_alt_19689, finch_size(__D_reached_19622_new_19648, 0), finch_size(__D_reached_19622_new_19648, 1))
                            else
                                ___D_reached_19622_new_19648_to_sparse_19706 = glam_release!(___D_reached_19622_new_19648_to_sparse_19706, glam_args)
                            end
                        else
                            ___D_reached_19622_new_19648_alt_19689 = glam_release!(___D_reached_19622_new_19648_alt_19689, glam_args)
                            ___D_reached_19622_new_19648_alt_19689 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19641, 0), finch_size(G, 1), ))
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_use_dense_19694, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_b2322cd058ea4d63a49381ab9caf2f3e(_active_19641, G, ___D_reached_19622_new_19648_use_dense_19694, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, ___D_reached_19622_new_19648_alt_19689, finch_size(_active_19641, 0), finch_size(_active_19641, 1), finch_size(G, 1))
                        end
                        ___D_reached_19622_new_19648_in_dense_19692 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_c92b6b293baf411b81c0022ddd6aa6c5(___D_reached_19622_new_19648_use_dense_19694, ___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_in_dense_19692)
                        ___D_reached_19622_new_19648_use_dense_19694 = glam_release!(___D_reached_19622_new_19648_use_dense_19694, glam_args)
                    else
                        __active_19641_in_dense_19675 = glam_release!(__active_19641_in_dense_19675, glam_args)
                        ___D_reached_19622_new_19648_size_19708 = glam_size(__D_reached_19622_new_19648, 0)
                        ___D_reached_19622_new_19648_size_19709 = glam_size(__D_reached_19622_new_19648, 1)
                        ___active_19641_alt_19672_size_19710 = glam_size(__active_19641_alt_19672, 0)
                        ___active_19641_alt_19672_stored_19711 = glam_dimension_size(__active_19641_alt_19672, 1)
                        _G_size_19712 = glam_size(G, 0)
                        ___D_reached_19622_new_19648_est_19714 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19622_new_19648_use_dense_19707 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_use_dense_19707, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_7b3631624e634a8093e3d86fc2d7645a(___active_19641_alt_19672_size_19710, ___active_19641_alt_19672_stored_19711, _G_size_19712, _G_stored_19713, ___D_reached_19622_new_19648_size_19708, ___D_reached_19622_new_19648_size_19709, ___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_est_19714, ___D_reached_19622_new_19648_use_dense_19707)
                        ___D_reached_19622_new_19648_est_19714 = glam_release!(___D_reached_19622_new_19648_est_19714, glam_args)
                        ___D_reached_19622_new_19648_size_19708 = glam_release!(___D_reached_19622_new_19648_size_19708, glam_args)
                        ___D_reached_19622_new_19648_size_19709 = glam_release!(___D_reached_19622_new_19648_size_19709, glam_args)
                        ___active_19641_alt_19672_size_19710 = glam_release!(___active_19641_alt_19672_size_19710, glam_args)
                        ___active_19641_alt_19672_stored_19711 = glam_release!(___active_19641_alt_19672_stored_19711, glam_args)
                        _G_size_19712 = glam_release!(_G_size_19712, glam_args)
                        if ___D_reached_19622_new_19648_use_dense_19707[]
                            ___D_reached_19622_new_19648_nnz_count_19693 = glam_release!(___D_reached_19622_new_19648_nnz_count_19693, glam_args)
                            __D_reached_19622_new_19648 = glam_release!(__D_reached_19622_new_19648, glam_args)
                            __D_reached_19622_new_19648 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19641_alt_19672, 0), finch_size(G, 1), ))
                            ___D_reached_19622_new_19648_nnz_count_19693 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_nnz_count_19693, ) = kernel_f97e172b70144d938eff8b5ea15c02f8(__active_19641_alt_19672, G, ___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, __D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, finch_size(__active_19641_alt_19672, 0), finch_size(__active_19641_alt_19672, 1), finch_size(G, 1))
                            ___D_reached_19622_new_19648_use_dense_19707 = glam_release!(___D_reached_19622_new_19648_use_dense_19707, glam_args)
                            ___D_reached_19622_new_19648_stored_19715 = glam_nnz(__D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, 0)
                            ___D_reached_19622_new_19648_stored_19716 = glam_nnz(__D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, 1)
                            ___D_reached_19622_new_19648_size_19717 = glam_size(__D_reached_19622_new_19648, 0)
                            ___D_reached_19622_new_19648_size_19718 = glam_size(__D_reached_19622_new_19648, 1)
                            ___D_reached_19622_new_19648_use_dense_19707 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19622_new_19648_to_sparse_19719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_to_sparse_19719, ___D_reached_19622_new_19648_use_dense_19707, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_c0533f16804145518e389877a5d5f3de(___D_reached_19622_new_19648_stored_19715, ___D_reached_19622_new_19648_stored_19716, ___D_reached_19622_new_19648_size_19717, ___D_reached_19622_new_19648_size_19718, ___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_use_dense_19707, ___D_reached_19622_new_19648_to_sparse_19719)
                            ___D_reached_19622_new_19648_size_19717 = glam_release!(___D_reached_19622_new_19648_size_19717, glam_args)
                            ___D_reached_19622_new_19648_size_19718 = glam_release!(___D_reached_19622_new_19648_size_19718, glam_args)
                            ___D_reached_19622_new_19648_stored_19715 = glam_release!(___D_reached_19622_new_19648_stored_19715, glam_args)
                            ___D_reached_19622_new_19648_stored_19716 = glam_release!(___D_reached_19622_new_19648_stored_19716, glam_args)
                            if ___D_reached_19622_new_19648_to_sparse_19719[]
                                ___D_reached_19622_new_19648_to_sparse_19719 = glam_release!(___D_reached_19622_new_19648_to_sparse_19719, glam_args)
                                ___D_reached_19622_new_19648_alt_19689 = glam_release!(___D_reached_19622_new_19648_alt_19689, glam_args)
                                ___D_reached_19622_new_19648_alt_19689 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19622_new_19648, 0), finch_size(__D_reached_19622_new_19648, 1), ))
                                (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_use_dense_19707, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_c96cf873e8e54c48ae2f5dbf89f78ed2(__D_reached_19622_new_19648, ___D_reached_19622_new_19648_use_dense_19707, __D_bucket_19608_prev_19640, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_alt_19689, finch_size(__D_reached_19622_new_19648, 0), finch_size(__D_reached_19622_new_19648, 1))
                            else
                                ___D_reached_19622_new_19648_to_sparse_19719 = glam_release!(___D_reached_19622_new_19648_to_sparse_19719, glam_args)
                            end
                        else
                            ___D_reached_19622_new_19648_alt_19689 = glam_release!(___D_reached_19622_new_19648_alt_19689, glam_args)
                            ___D_reached_19622_new_19648_alt_19689 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19641_alt_19672, 0), finch_size(G, 1), ))
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_use_dense_19707, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_0f2e913005894e1cbb5f7b56f9f1774d(__active_19641_alt_19672, G, ___D_reached_19622_new_19648_use_dense_19707, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, ___D_reached_19622_new_19648_alt_19689, finch_size(__active_19641_alt_19672, 0), finch_size(__active_19641_alt_19672, 1), finch_size(G, 1))
                        end
                        ___D_reached_19622_new_19648_in_dense_19692 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_c92b6b293baf411b81c0022ddd6aa6c5(___D_reached_19622_new_19648_use_dense_19707, ___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ___D_reached_19622_new_19648_in_dense_19692)
                        ___D_reached_19622_new_19648_use_dense_19707 = glam_release!(___D_reached_19622_new_19648_use_dense_19707, glam_args)
                    end
                    if ___D_reached_19622_new_19648_in_dense_19692[]
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_d8367753466946dda4c2e7851d0d7000(D, __D_reached_19622_new_19648, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, G, finch_size(D, 0), finch_size(D, 1))
                        __active_19641_size_19678 = glam_size(_active_19641, 0)
                        __active_19641_size_19679 = glam_size(_active_19641, 1)
                        ___D_reached_19622_new_19648_stored_19680 = glam_nnz(__D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, 0)
                        ___D_reached_19622_new_19648_stored_19681 = glam_nnz(__D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, 1)
                        __active_19641_est_19682 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19641_use_dense_19677 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_2abbd4685a83419ab90993111af74ef2(___D_reached_19622_new_19648_stored_19680, ___D_reached_19622_new_19648_stored_19681, __active_19641_size_19678, __active_19641_size_19679, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_est_19682, __active_19641_use_dense_19677)
                        ___D_reached_19622_new_19648_stored_19680 = glam_release!(___D_reached_19622_new_19648_stored_19680, glam_args)
                        ___D_reached_19622_new_19648_stored_19681 = glam_release!(___D_reached_19622_new_19648_stored_19681, glam_args)
                        __active_19641_est_19682 = glam_release!(__active_19641_est_19682, glam_args)
                        __active_19641_size_19678 = glam_release!(__active_19641_size_19678, glam_args)
                        __active_19641_size_19679 = glam_release!(__active_19641_size_19679, glam_args)
                        if __active_19641_use_dense_19677[]
                            __active_19641_nnz_count_19676 = glam_release!(__active_19641_nnz_count_19676, glam_args)
                            _active_19641 = glam_release!(_active_19641, glam_args)
                            _active_19641 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_19622_new_19648, 0), finch_size(__D_reached_19622_new_19648, 1), ))
                            __active_19641_nnz_count_19676 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_nnz_count_19676, ) = kernel_1b6647629be54ea69d8d8ae402520dd3(__D_reached_19622_new_19648, __D_bucket_19608_prev_19640, D, _lo_19620, _hi_19621, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, G, _active_19641, __active_19641_nnz_count_19676, finch_size(__D_reached_19622_new_19648, 0), finch_size(__D_reached_19622_new_19648, 1))
                            __active_19641_use_dense_19677 = glam_release!(__active_19641_use_dense_19677, glam_args)
                            __active_19641_stored_19683 = glam_nnz(_active_19641, __active_19641_nnz_count_19676, 0)
                            __active_19641_stored_19684 = glam_nnz(_active_19641, __active_19641_nnz_count_19676, 1)
                            __active_19641_size_19685 = glam_size(_active_19641, 0)
                            __active_19641_size_19686 = glam_size(_active_19641, 1)
                            __active_19641_use_dense_19677 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19641_to_sparse_19687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_to_sparse_19687, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_dd413be351554c99994f49b7ef04fede(__active_19641_stored_19683, __active_19641_stored_19684, __active_19641_size_19685, __active_19641_size_19686, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_use_dense_19677, __active_19641_to_sparse_19687)
                            __active_19641_size_19685 = glam_release!(__active_19641_size_19685, glam_args)
                            __active_19641_size_19686 = glam_release!(__active_19641_size_19686, glam_args)
                            __active_19641_stored_19683 = glam_release!(__active_19641_stored_19683, glam_args)
                            __active_19641_stored_19684 = glam_release!(__active_19641_stored_19684, glam_args)
                            if __active_19641_to_sparse_19687[]
                                __active_19641_to_sparse_19687 = glam_release!(__active_19641_to_sparse_19687, glam_args)
                                __active_19641_alt_19672 = glam_release!(__active_19641_alt_19672, glam_args)
                                __active_19641_alt_19672 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19641, 0), finch_size(_active_19641, 1), ))
                                (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_a269e137e2f64746a68fabfcc06357ca(_active_19641, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_alt_19672, finch_size(_active_19641, 0), finch_size(_active_19641, 1))
                            else
                                __active_19641_to_sparse_19687 = glam_release!(__active_19641_to_sparse_19687, glam_args)
                            end
                        else
                            __active_19641_alt_19672 = glam_release!(__active_19641_alt_19672, glam_args)
                            __active_19641_alt_19672 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19622_new_19648, 0), finch_size(__D_reached_19622_new_19648, 1), ))
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_7c3f5b2bab80479fb77b8e395c71f4a8(__D_reached_19622_new_19648, __D_bucket_19608_prev_19640, D, _lo_19620, _hi_19621, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _start_19607, G, __active_19641_alt_19672, finch_size(__D_reached_19622_new_19648, 0), finch_size(__D_reached_19622_new_19648, 1))
                        end
                    else
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_1a91b5b5a7a540e5a3f8d8f59dd48665(D, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, G, finch_size(D, 0), finch_size(D, 1))
                        __active_19641_size_19678 = glam_size(_active_19641, 0)
                        __active_19641_size_19679 = glam_size(_active_19641, 1)
                        ___D_reached_19622_new_19648_stored_19680 = glam_dimension_size(___D_reached_19622_new_19648_alt_19689, 0)
                        ___D_reached_19622_new_19648_stored_19681 = glam_dimension_size(___D_reached_19622_new_19648_alt_19689, 1)
                        __active_19641_est_19682 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19641_use_dense_19677 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_2abbd4685a83419ab90993111af74ef2(___D_reached_19622_new_19648_stored_19680, ___D_reached_19622_new_19648_stored_19681, __active_19641_size_19678, __active_19641_size_19679, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_est_19682, __active_19641_use_dense_19677)
                        ___D_reached_19622_new_19648_stored_19680 = glam_release!(___D_reached_19622_new_19648_stored_19680, glam_args)
                        ___D_reached_19622_new_19648_stored_19681 = glam_release!(___D_reached_19622_new_19648_stored_19681, glam_args)
                        __active_19641_est_19682 = glam_release!(__active_19641_est_19682, glam_args)
                        __active_19641_size_19678 = glam_release!(__active_19641_size_19678, glam_args)
                        __active_19641_size_19679 = glam_release!(__active_19641_size_19679, glam_args)
                        if __active_19641_use_dense_19677[]
                            __active_19641_nnz_count_19676 = glam_release!(__active_19641_nnz_count_19676, glam_args)
                            _active_19641 = glam_release!(_active_19641, glam_args)
                            _active_19641 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19622_new_19648_alt_19689, 0), finch_size(___D_reached_19622_new_19648_alt_19689, 1), ))
                            __active_19641_nnz_count_19676 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_nnz_count_19676, ) = kernel_0cbf96c104824507a8067e19d4d77f88(___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, D, _lo_19620, _hi_19621, ___D_reached_19622_new_19648_in_dense_19692, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, G, _active_19641, __active_19641_nnz_count_19676, finch_size(___D_reached_19622_new_19648_alt_19689, 0), finch_size(___D_reached_19622_new_19648_alt_19689, 1))
                            __active_19641_use_dense_19677 = glam_release!(__active_19641_use_dense_19677, glam_args)
                            __active_19641_stored_19683 = glam_nnz(_active_19641, __active_19641_nnz_count_19676, 0)
                            __active_19641_stored_19684 = glam_nnz(_active_19641, __active_19641_nnz_count_19676, 1)
                            __active_19641_size_19685 = glam_size(_active_19641, 0)
                            __active_19641_size_19686 = glam_size(_active_19641, 1)
                            __active_19641_use_dense_19677 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19641_to_sparse_19687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_to_sparse_19687, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_dd413be351554c99994f49b7ef04fede(__active_19641_stored_19683, __active_19641_stored_19684, __active_19641_size_19685, __active_19641_size_19686, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_use_dense_19677, __active_19641_to_sparse_19687)
                            __active_19641_size_19685 = glam_release!(__active_19641_size_19685, glam_args)
                            __active_19641_size_19686 = glam_release!(__active_19641_size_19686, glam_args)
                            __active_19641_stored_19683 = glam_release!(__active_19641_stored_19683, glam_args)
                            __active_19641_stored_19684 = glam_release!(__active_19641_stored_19684, glam_args)
                            if __active_19641_to_sparse_19687[]
                                __active_19641_to_sparse_19687 = glam_release!(__active_19641_to_sparse_19687, glam_args)
                                __active_19641_alt_19672 = glam_release!(__active_19641_alt_19672, glam_args)
                                __active_19641_alt_19672 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19641, 0), finch_size(_active_19641, 1), ))
                                (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_a269e137e2f64746a68fabfcc06357ca(_active_19641, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_alt_19672, finch_size(_active_19641, 0), finch_size(_active_19641, 1))
                            else
                                __active_19641_to_sparse_19687 = glam_release!(__active_19641_to_sparse_19687, glam_args)
                            end
                        else
                            __active_19641_alt_19672 = glam_release!(__active_19641_alt_19672, glam_args)
                            __active_19641_alt_19672 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19622_new_19648_alt_19689, 0), finch_size(___D_reached_19622_new_19648_alt_19689, 1), ))
                            (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_6b3386993dbb4813af76ccc3a4edfab9(___D_reached_19622_new_19648_alt_19689, __D_bucket_19608_prev_19640, D, _lo_19620, _hi_19621, ___D_reached_19622_new_19648_in_dense_19692, __D_reached_19622_new_19648, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _start_19607, G, __active_19641_alt_19672, finch_size(___D_reached_19622_new_19648_alt_19689, 0), finch_size(___D_reached_19622_new_19648_alt_19689, 1))
                        end
                    end
                    __active_19641_in_dense_19675 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_in_dense_19675, __active_19641_use_dense_19677, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_02bd5b3433cc423cba04cbaa1158eb8f(__active_19641_use_dense_19677, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, __active_19641_in_dense_19675)
                    if __active_19641_use_dense_19677[]
                        __active_19641_use_dense_19677 = glam_release!(__active_19641_use_dense_19677, glam_args)
                        _changed_19649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_in_dense_19675, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _changed_19649, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_313b5fc03906460f9d548361795314f6(_active_19641, D, _lo_19620, _hi_19621, __D_bucket_19608_prev_19640, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_in_dense_19675, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, G, _changed_19649, finch_size(_active_19641, 0), finch_size(_active_19641, 1))
                    else
                        __active_19641_use_dense_19677 = glam_release!(__active_19641_use_dense_19677, glam_args)
                        _changed_19649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_bucket_19608_prev_19640, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_in_dense_19675, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _changed_19649, _delta_19606, _hi_19621, _lo_19620, _start_19607, D, G, ) = kernel_c4547a6eafb74767904083124e05e6ab(__active_19641_alt_19672, D, _lo_19620, _hi_19621, __D_bucket_19608_prev_19640, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_reached_19622_new_19648, __active_19641_in_dense_19675, _G_stored_19700, _G_stored_19713, _active_19641, _bucket_19618, _delta_19606, _start_19607, G, _changed_19649, finch_size(__active_19641_alt_19672, 0), finch_size(__active_19641_alt_19672, 1))
                    end
                end
                _changed_19649 = glam_release!(_changed_19649, glam_args)
                __active_19641_in_alt_19688 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_reached_19622_new_19648, __active_19641_alt_19672, __active_19641_in_alt_19688, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, D, G, ) = kernel_69f75af26aa043b29d41a449ff9ea7e8(__active_19641_in_dense_19675, ___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_dense_19692, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, D, G, __active_19641_in_alt_19688)
                __D_bucket_19608_prev_19640 = glam_release!(__D_bucket_19608_prev_19640, glam_args)
                __active_19641_in_dense_19675 = glam_release!(__active_19641_in_dense_19675, glam_args)
                __active_19641_nnz_count_19676 = glam_release!(__active_19641_nnz_count_19676, glam_args)
                _active_19641 = glam_release!(_active_19641, glam_args)
                _hi_19621 = glam_release!(_hi_19621, glam_args)
                _lo_19620 = glam_release!(_lo_19620, glam_args)
                if __active_19641_in_alt_19688[]
                    __active_19641_in_alt_19688 = glam_release!(__active_19641_in_alt_19688, glam_args)
                else
                    __active_19641_in_alt_19688 = glam_release!(__active_19641_in_alt_19688, glam_args)
                end
                ___D_reached_19622_new_19648_in_alt_19720 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19622_new_19648_alt_19689, ___D_reached_19622_new_19648_in_alt_19720, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, D, G, ) = kernel_1c375ce29c8c4cc4b147c1dd4691c85d(___D_reached_19622_new_19648_in_dense_19692, ___D_reached_19622_new_19648_alt_19689, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, D, G, ___D_reached_19622_new_19648_in_alt_19720)
                ___D_reached_19622_new_19648_in_dense_19692 = glam_release!(___D_reached_19622_new_19648_in_dense_19692, glam_args)
                if ___D_reached_19622_new_19648_in_alt_19720[]
                    ___D_reached_19622_new_19648_in_alt_19720 = glam_release!(___D_reached_19622_new_19648_in_alt_19720, glam_args)
                    ___D_reached_19622_new_19648_nnz_count_19693 = glam_release!(___D_reached_19622_new_19648_nnz_count_19693, glam_args)
                    __D_reached_19622_new_19648 = glam_release!(__D_reached_19622_new_19648, glam_args)
                    __D_reached_19622_new_19648 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19622_new_19648_alt_19689, 0), finch_size(___D_reached_19622_new_19648_alt_19689, 1), ))
                    ___D_reached_19622_new_19648_nnz_count_19693 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (___D_reached_19622_new_19648_alt_19689, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, D, G, ___D_reached_19622_new_19648_nnz_count_19693, ) = kernel_ceda633471864a9c95a3f1494c605d8b(___D_reached_19622_new_19648_alt_19689, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _delta_19606, _start_19607, D, G, __D_reached_19622_new_19648, ___D_reached_19622_new_19648_nnz_count_19693, finch_size(___D_reached_19622_new_19648_alt_19689, 0), finch_size(___D_reached_19622_new_19648_alt_19689, 1))
                else
                    ___D_reached_19622_new_19648_in_alt_19720 = glam_release!(___D_reached_19622_new_19648_in_alt_19720, glam_args)
                end
                _remaining_19619 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19622_new_19648_alt_19689, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, _bucket_19618, _condition_19625, _delta_19606, _start_19607, D, G, ) = kernel_9e43638207614f2e987ed87b360d1775(_bucket_19618, D, _start_19607, _delta_19606, ___D_reached_19622_new_19648_alt_19689, __D_reached_19622_new_19648, __active_19641_alt_19672, _G_stored_19700, _G_stored_19713, G, _remaining_19619, _condition_19625, finch_size(D, 0), finch_size(D, 1))
                _remaining_19619 = glam_release!(_remaining_19619, glam_args)
            end
            _condition_19625 = glam_release!(_condition_19625, glam_args)
            ___D_reached_19622_new_19648_alt_19689 = glam_release!(___D_reached_19622_new_19648_alt_19689, glam_args)
            ___D_reached_19622_new_19648_nnz_count_19693 = glam_release!(___D_reached_19622_new_19648_nnz_count_19693, glam_args)
            __D_reached_19622_new_19648 = glam_release!(__D_reached_19622_new_19648, glam_args)
            __active_19641_alt_19672 = glam_release!(__active_19641_alt_19672, glam_args)
            _G_stored_19700 = glam_release!(_G_stored_19700, glam_args)
            _G_stored_19713 = glam_release!(_G_stored_19713, glam_args)
            _bucket_19618 = glam_release!(_bucket_19618, glam_args)
            _delta_19606 = glam_release!(_delta_19606, glam_args)
            _start_19607 = glam_release!(_start_19607, glam_args)
        else
            _condition_19637 = glam_release!(_condition_19637, glam_args)
            _G_L_19611 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_19614 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (_D_bucket_19608, _G_H_19614, _G_L_19611, _delta_19606, _init_arg_19609, _init_arg_19610, _start_19607, D, ) = kernel_db7407b9993f4934a22c49e7940e8261(_delta_19606, G, _D_bucket_19608, _init_arg_19609, _init_arg_19610, _start_19607, D, _G_L_19611, _G_H_19614, finch_size(G, 0), finch_size(G, 1))
            _D_reached_19630 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19609[]) * Int(_init_arg_19610[]))), Int(_init_arg_19610[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19609[]) + 1)), zeros(Bool, Int(_init_arg_19609[]) * Int(_init_arg_19610[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19609[])))
            _init_arg_19609 = glam_release!(_init_arg_19609, glam_args)
            _init_arg_19610 = glam_release!(_init_arg_19610, glam_args)
            _bucket_19626 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19627 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19636 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_19608, _D_reached_19630, _G_H_19614, _G_L_19611, _bucket_19626, _condition_19636, _delta_19606, _start_19607, D, ) = kernel_8f6519dcacf34e8f8f8e19071706d285(_D_bucket_19608, _D_reached_19630, _G_H_19614, _G_L_19611, _delta_19606, _start_19607, D, _bucket_19626, _remaining_19627, _condition_19636)
            _remaining_19627 = glam_release!(_remaining_19627, glam_args)
            _init_arg_19658 = glam_size(_D_bucket_19608, 0)
            _init_arg_19659 = glam_size(_D_bucket_19608, 1)
            _D_bucket_19608 = glam_release!(_D_bucket_19608, glam_args)
            _active_19643 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19658[]) * Int(_init_arg_19659[]))), Int(_init_arg_19659[])), Int(_init_arg_19658[])))
            _init_arg_19658 = glam_release!(_init_arg_19658, glam_args)
            _init_arg_19659 = glam_release!(_init_arg_19659, glam_args)
            __active_19643_nnz_count_19725 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19643_nnz_count_19725 = glam_release!(__active_19643_nnz_count_19725, glam_args)
            _init_arg_19662 = glam_size(_D_reached_19630, 0)
            _init_arg_19663 = glam_size(_D_reached_19630, 1)
            _D_reached_19630 = glam_release!(_D_reached_19630, glam_args)
            __D_reached_19630_new_19656 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19662[]) * Int(_init_arg_19663[]))), Int(_init_arg_19663[])), Int(_init_arg_19662[])))
            _init_arg_19662 = glam_release!(_init_arg_19662, glam_args)
            _init_arg_19663 = glam_release!(_init_arg_19663, glam_args)
            ___D_reached_19630_new_19656_nnz_count_19742 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19722 = glam_size(_active_19643, 0)
            _init_arg_19723 = glam_size(_active_19643, 1)
            _active_19643 = glam_release!(_active_19643, glam_args)
            __active_19643_alt_19721 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19722[]) * Int(_init_arg_19723[]))), Int(_init_arg_19723[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19722[]) + 1)), zeros(Bool, Int(_init_arg_19722[]) * Int(_init_arg_19723[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19722[])))
            _init_arg_19722 = glam_release!(_init_arg_19722, glam_args)
            _init_arg_19723 = glam_release!(_init_arg_19723, glam_args)
            _init_arg_19739 = glam_size(__D_reached_19630_new_19656, 0)
            _init_arg_19740 = glam_size(__D_reached_19630_new_19656, 1)
            ___D_reached_19630_new_19656_alt_19738 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19739[]) * Int(_init_arg_19740[]))), Int(_init_arg_19740[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19739[]) + 1)), zeros(Bool, Int(_init_arg_19739[]) * Int(_init_arg_19740[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19739[])))
            _init_arg_19739 = glam_release!(_init_arg_19739, glam_args)
            _init_arg_19740 = glam_release!(_init_arg_19740, glam_args)
            __G_L_19611_stored_19749 = glam_dimension_size(_G_L_19611, 1)
            __G_L_19611_stored_19762 = glam_dimension_size(_G_L_19611, 1)
            while _condition_19636[]
                _condition_19636 = glam_release!(_condition_19636, glam_args)
                _lo_19628 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19629 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_19643 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_19608_prev_19642 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_19657 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19643_in_dense_19724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_19630_new_19656_in_dense_19741 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19643_nnz_count_19725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_in_dense_19724, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _changed_19657, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_nnz_count_19725, ) = kernel_fb3b95b483e546218c028620dd9260c1(_start_19607, _bucket_19626, _delta_19606, D, ___D_reached_19630_new_19656_alt_19738, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _lo_19628, _hi_19629, _active_19643, __D_bucket_19608_prev_19642, _changed_19657, __active_19643_in_dense_19724, ___D_reached_19630_new_19656_in_dense_19741, __active_19643_nnz_count_19725, finch_size(D, 0), finch_size(D, 1))
                while _changed_19657[]
                    _changed_19657 = glam_release!(_changed_19657, glam_args)
                    ___D_reached_19630_new_19656_in_dense_19741 = glam_release!(___D_reached_19630_new_19656_in_dense_19741, glam_args)
                    if __active_19643_in_dense_19724[]
                        __active_19643_in_dense_19724 = glam_release!(__active_19643_in_dense_19724, glam_args)
                        ___D_reached_19630_new_19656_size_19744 = glam_size(__D_reached_19630_new_19656, 0)
                        ___D_reached_19630_new_19656_size_19745 = glam_size(__D_reached_19630_new_19656, 1)
                        __active_19643_stored_19746 = glam_nnz(_active_19643, __active_19643_nnz_count_19725, 0)
                        __active_19643_stored_19747 = glam_nnz(_active_19643, __active_19643_nnz_count_19725, 1)
                        __G_L_19611_size_19748 = glam_size(_G_L_19611, 0)
                        ___D_reached_19630_new_19656_est_19750 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19630_new_19656_use_dense_19743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_use_dense_19743, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_a35401dc0d314ac68939753040330c5a(__active_19643_stored_19746, __active_19643_stored_19747, __G_L_19611_size_19748, __G_L_19611_stored_19749, ___D_reached_19630_new_19656_size_19744, ___D_reached_19630_new_19656_size_19745, ___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_est_19750, ___D_reached_19630_new_19656_use_dense_19743)
                        ___D_reached_19630_new_19656_est_19750 = glam_release!(___D_reached_19630_new_19656_est_19750, glam_args)
                        ___D_reached_19630_new_19656_size_19744 = glam_release!(___D_reached_19630_new_19656_size_19744, glam_args)
                        ___D_reached_19630_new_19656_size_19745 = glam_release!(___D_reached_19630_new_19656_size_19745, glam_args)
                        __G_L_19611_size_19748 = glam_release!(__G_L_19611_size_19748, glam_args)
                        __active_19643_stored_19746 = glam_release!(__active_19643_stored_19746, glam_args)
                        __active_19643_stored_19747 = glam_release!(__active_19643_stored_19747, glam_args)
                        if ___D_reached_19630_new_19656_use_dense_19743[]
                            ___D_reached_19630_new_19656_nnz_count_19742 = glam_release!(___D_reached_19630_new_19656_nnz_count_19742, glam_args)
                            __D_reached_19630_new_19656 = glam_release!(__D_reached_19630_new_19656, glam_args)
                            __D_reached_19630_new_19656 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19643, 0), finch_size(_G_L_19611, 1), ))
                            ___D_reached_19630_new_19656_nnz_count_19742 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_nnz_count_19742, ) = kernel_828aeda0134942d5ade330b33ffaf44b(_active_19643, _G_L_19611, ___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, finch_size(_active_19643, 0), finch_size(_active_19643, 1), finch_size(_G_L_19611, 1))
                            ___D_reached_19630_new_19656_use_dense_19743 = glam_release!(___D_reached_19630_new_19656_use_dense_19743, glam_args)
                            ___D_reached_19630_new_19656_stored_19751 = glam_nnz(__D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, 0)
                            ___D_reached_19630_new_19656_stored_19752 = glam_nnz(__D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, 1)
                            ___D_reached_19630_new_19656_size_19753 = glam_size(__D_reached_19630_new_19656, 0)
                            ___D_reached_19630_new_19656_size_19754 = glam_size(__D_reached_19630_new_19656, 1)
                            ___D_reached_19630_new_19656_use_dense_19743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19630_new_19656_to_sparse_19755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_to_sparse_19755, ___D_reached_19630_new_19656_use_dense_19743, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_3e55c3fc7bd64ce4a3a70a7b079864e5(___D_reached_19630_new_19656_stored_19751, ___D_reached_19630_new_19656_stored_19752, ___D_reached_19630_new_19656_size_19753, ___D_reached_19630_new_19656_size_19754, ___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_use_dense_19743, ___D_reached_19630_new_19656_to_sparse_19755)
                            ___D_reached_19630_new_19656_size_19753 = glam_release!(___D_reached_19630_new_19656_size_19753, glam_args)
                            ___D_reached_19630_new_19656_size_19754 = glam_release!(___D_reached_19630_new_19656_size_19754, glam_args)
                            ___D_reached_19630_new_19656_stored_19751 = glam_release!(___D_reached_19630_new_19656_stored_19751, glam_args)
                            ___D_reached_19630_new_19656_stored_19752 = glam_release!(___D_reached_19630_new_19656_stored_19752, glam_args)
                            if ___D_reached_19630_new_19656_to_sparse_19755[]
                                ___D_reached_19630_new_19656_to_sparse_19755 = glam_release!(___D_reached_19630_new_19656_to_sparse_19755, glam_args)
                                ___D_reached_19630_new_19656_alt_19738 = glam_release!(___D_reached_19630_new_19656_alt_19738, glam_args)
                                ___D_reached_19630_new_19656_alt_19738 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19630_new_19656, 0), finch_size(__D_reached_19630_new_19656, 1), ))
                                (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_use_dense_19743, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_272b04c7d8114a3c91c80951ecfa087d(__D_reached_19630_new_19656, ___D_reached_19630_new_19656_use_dense_19743, __D_bucket_19608_prev_19642, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_alt_19738, finch_size(__D_reached_19630_new_19656, 0), finch_size(__D_reached_19630_new_19656, 1))
                            else
                                ___D_reached_19630_new_19656_to_sparse_19755 = glam_release!(___D_reached_19630_new_19656_to_sparse_19755, glam_args)
                            end
                        else
                            ___D_reached_19630_new_19656_alt_19738 = glam_release!(___D_reached_19630_new_19656_alt_19738, glam_args)
                            ___D_reached_19630_new_19656_alt_19738 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19643, 0), finch_size(_G_L_19611, 1), ))
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_use_dense_19743, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_6277d4a60ed345938035f8c9451c2edc(_active_19643, _G_L_19611, ___D_reached_19630_new_19656_use_dense_19743, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_alt_19738, finch_size(_active_19643, 0), finch_size(_active_19643, 1), finch_size(_G_L_19611, 1))
                        end
                        ___D_reached_19630_new_19656_in_dense_19741 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_ebb716043536430295e865bc6b939d94(___D_reached_19630_new_19656_use_dense_19743, ___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_in_dense_19741)
                        ___D_reached_19630_new_19656_use_dense_19743 = glam_release!(___D_reached_19630_new_19656_use_dense_19743, glam_args)
                    else
                        __active_19643_in_dense_19724 = glam_release!(__active_19643_in_dense_19724, glam_args)
                        ___D_reached_19630_new_19656_size_19757 = glam_size(__D_reached_19630_new_19656, 0)
                        ___D_reached_19630_new_19656_size_19758 = glam_size(__D_reached_19630_new_19656, 1)
                        ___active_19643_alt_19721_size_19759 = glam_size(__active_19643_alt_19721, 0)
                        ___active_19643_alt_19721_stored_19760 = glam_dimension_size(__active_19643_alt_19721, 1)
                        __G_L_19611_size_19761 = glam_size(_G_L_19611, 0)
                        ___D_reached_19630_new_19656_est_19763 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19630_new_19656_use_dense_19756 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_use_dense_19756, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_0580b1f841994bedb3f08e98d9e3d25d(___active_19643_alt_19721_size_19759, ___active_19643_alt_19721_stored_19760, __G_L_19611_size_19761, __G_L_19611_stored_19762, ___D_reached_19630_new_19656_size_19757, ___D_reached_19630_new_19656_size_19758, ___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_est_19763, ___D_reached_19630_new_19656_use_dense_19756)
                        ___D_reached_19630_new_19656_est_19763 = glam_release!(___D_reached_19630_new_19656_est_19763, glam_args)
                        ___D_reached_19630_new_19656_size_19757 = glam_release!(___D_reached_19630_new_19656_size_19757, glam_args)
                        ___D_reached_19630_new_19656_size_19758 = glam_release!(___D_reached_19630_new_19656_size_19758, glam_args)
                        ___active_19643_alt_19721_size_19759 = glam_release!(___active_19643_alt_19721_size_19759, glam_args)
                        ___active_19643_alt_19721_stored_19760 = glam_release!(___active_19643_alt_19721_stored_19760, glam_args)
                        __G_L_19611_size_19761 = glam_release!(__G_L_19611_size_19761, glam_args)
                        if ___D_reached_19630_new_19656_use_dense_19756[]
                            ___D_reached_19630_new_19656_nnz_count_19742 = glam_release!(___D_reached_19630_new_19656_nnz_count_19742, glam_args)
                            __D_reached_19630_new_19656 = glam_release!(__D_reached_19630_new_19656, glam_args)
                            __D_reached_19630_new_19656 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19643_alt_19721, 0), finch_size(_G_L_19611, 1), ))
                            ___D_reached_19630_new_19656_nnz_count_19742 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_nnz_count_19742, ) = kernel_7f1cdd82a4924b56a27f32a72bc49686(__active_19643_alt_19721, _G_L_19611, ___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __G_L_19611_stored_19749, __G_L_19611_stored_19762, _G_H_19614, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, finch_size(__active_19643_alt_19721, 0), finch_size(__active_19643_alt_19721, 1), finch_size(_G_L_19611, 1))
                            ___D_reached_19630_new_19656_use_dense_19756 = glam_release!(___D_reached_19630_new_19656_use_dense_19756, glam_args)
                            ___D_reached_19630_new_19656_stored_19764 = glam_nnz(__D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, 0)
                            ___D_reached_19630_new_19656_stored_19765 = glam_nnz(__D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, 1)
                            ___D_reached_19630_new_19656_size_19766 = glam_size(__D_reached_19630_new_19656, 0)
                            ___D_reached_19630_new_19656_size_19767 = glam_size(__D_reached_19630_new_19656, 1)
                            ___D_reached_19630_new_19656_use_dense_19756 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19630_new_19656_to_sparse_19768 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_to_sparse_19768, ___D_reached_19630_new_19656_use_dense_19756, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_3e55c3fc7bd64ce4a3a70a7b079864e5(___D_reached_19630_new_19656_stored_19764, ___D_reached_19630_new_19656_stored_19765, ___D_reached_19630_new_19656_size_19766, ___D_reached_19630_new_19656_size_19767, ___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_use_dense_19756, ___D_reached_19630_new_19656_to_sparse_19768)
                            ___D_reached_19630_new_19656_size_19766 = glam_release!(___D_reached_19630_new_19656_size_19766, glam_args)
                            ___D_reached_19630_new_19656_size_19767 = glam_release!(___D_reached_19630_new_19656_size_19767, glam_args)
                            ___D_reached_19630_new_19656_stored_19764 = glam_release!(___D_reached_19630_new_19656_stored_19764, glam_args)
                            ___D_reached_19630_new_19656_stored_19765 = glam_release!(___D_reached_19630_new_19656_stored_19765, glam_args)
                            if ___D_reached_19630_new_19656_to_sparse_19768[]
                                ___D_reached_19630_new_19656_to_sparse_19768 = glam_release!(___D_reached_19630_new_19656_to_sparse_19768, glam_args)
                                ___D_reached_19630_new_19656_alt_19738 = glam_release!(___D_reached_19630_new_19656_alt_19738, glam_args)
                                ___D_reached_19630_new_19656_alt_19738 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19630_new_19656, 0), finch_size(__D_reached_19630_new_19656, 1), ))
                                (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_use_dense_19756, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_272b04c7d8114a3c91c80951ecfa087d(__D_reached_19630_new_19656, ___D_reached_19630_new_19656_use_dense_19756, __D_bucket_19608_prev_19642, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_alt_19738, finch_size(__D_reached_19630_new_19656, 0), finch_size(__D_reached_19630_new_19656, 1))
                            else
                                ___D_reached_19630_new_19656_to_sparse_19768 = glam_release!(___D_reached_19630_new_19656_to_sparse_19768, glam_args)
                            end
                        else
                            ___D_reached_19630_new_19656_alt_19738 = glam_release!(___D_reached_19630_new_19656_alt_19738, glam_args)
                            ___D_reached_19630_new_19656_alt_19738 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19643_alt_19721, 0), finch_size(_G_L_19611, 1), ))
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_use_dense_19756, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_daa168c7a5394f5ca74736c5491e8eb8(__active_19643_alt_19721, _G_L_19611, ___D_reached_19630_new_19656_use_dense_19756, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, _G_H_19614, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_alt_19738, finch_size(__active_19643_alt_19721, 0), finch_size(__active_19643_alt_19721, 1), finch_size(_G_L_19611, 1))
                        end
                        ___D_reached_19630_new_19656_in_dense_19741 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_ebb716043536430295e865bc6b939d94(___D_reached_19630_new_19656_use_dense_19756, ___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_in_dense_19741)
                        ___D_reached_19630_new_19656_use_dense_19756 = glam_release!(___D_reached_19630_new_19656_use_dense_19756, glam_args)
                    end
                    if ___D_reached_19630_new_19656_in_dense_19741[]
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_e6cda479c83a44ab8addd7af301dd25c(D, __D_reached_19630_new_19656, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, finch_size(D, 0), finch_size(D, 1))
                        __active_19643_size_19727 = glam_size(_active_19643, 0)
                        __active_19643_size_19728 = glam_size(_active_19643, 1)
                        ___D_reached_19630_new_19656_stored_19729 = glam_nnz(__D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, 0)
                        ___D_reached_19630_new_19656_stored_19730 = glam_nnz(__D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, 1)
                        __active_19643_est_19731 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19643_use_dense_19726 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_6ed220aab6d0419b863aea5465d84d6b(___D_reached_19630_new_19656_stored_19729, ___D_reached_19630_new_19656_stored_19730, __active_19643_size_19727, __active_19643_size_19728, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_est_19731, __active_19643_use_dense_19726)
                        ___D_reached_19630_new_19656_stored_19729 = glam_release!(___D_reached_19630_new_19656_stored_19729, glam_args)
                        ___D_reached_19630_new_19656_stored_19730 = glam_release!(___D_reached_19630_new_19656_stored_19730, glam_args)
                        __active_19643_est_19731 = glam_release!(__active_19643_est_19731, glam_args)
                        __active_19643_size_19727 = glam_release!(__active_19643_size_19727, glam_args)
                        __active_19643_size_19728 = glam_release!(__active_19643_size_19728, glam_args)
                        if __active_19643_use_dense_19726[]
                            __active_19643_nnz_count_19725 = glam_release!(__active_19643_nnz_count_19725, glam_args)
                            _active_19643 = glam_release!(_active_19643, glam_args)
                            _active_19643 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_19630_new_19656, 0), finch_size(__D_reached_19630_new_19656, 1), ))
                            __active_19643_nnz_count_19725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_nnz_count_19725, ) = kernel_ee4856be59084775a19e63e6040fa447(__D_reached_19630_new_19656, __D_bucket_19608_prev_19642, D, _lo_19628, _hi_19629, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _start_19607, _active_19643, __active_19643_nnz_count_19725, finch_size(__D_reached_19630_new_19656, 0), finch_size(__D_reached_19630_new_19656, 1))
                            __active_19643_use_dense_19726 = glam_release!(__active_19643_use_dense_19726, glam_args)
                            __active_19643_stored_19732 = glam_nnz(_active_19643, __active_19643_nnz_count_19725, 0)
                            __active_19643_stored_19733 = glam_nnz(_active_19643, __active_19643_nnz_count_19725, 1)
                            __active_19643_size_19734 = glam_size(_active_19643, 0)
                            __active_19643_size_19735 = glam_size(_active_19643, 1)
                            __active_19643_use_dense_19726 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19643_to_sparse_19736 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_to_sparse_19736, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_5ee4d5e8cd5348fdb46d786f7e1eae2f(__active_19643_stored_19732, __active_19643_stored_19733, __active_19643_size_19734, __active_19643_size_19735, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_use_dense_19726, __active_19643_to_sparse_19736)
                            __active_19643_size_19734 = glam_release!(__active_19643_size_19734, glam_args)
                            __active_19643_size_19735 = glam_release!(__active_19643_size_19735, glam_args)
                            __active_19643_stored_19732 = glam_release!(__active_19643_stored_19732, glam_args)
                            __active_19643_stored_19733 = glam_release!(__active_19643_stored_19733, glam_args)
                            if __active_19643_to_sparse_19736[]
                                __active_19643_to_sparse_19736 = glam_release!(__active_19643_to_sparse_19736, glam_args)
                                __active_19643_alt_19721 = glam_release!(__active_19643_alt_19721, glam_args)
                                __active_19643_alt_19721 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19643, 0), finch_size(_active_19643, 1), ))
                                (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_b2a086d6de8a483cafd79055276588ce(_active_19643, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_alt_19721, finch_size(_active_19643, 0), finch_size(_active_19643, 1))
                            else
                                __active_19643_to_sparse_19736 = glam_release!(__active_19643_to_sparse_19736, glam_args)
                            end
                        else
                            __active_19643_alt_19721 = glam_release!(__active_19643_alt_19721, glam_args)
                            __active_19643_alt_19721 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19630_new_19656, 0), finch_size(__D_reached_19630_new_19656, 1), ))
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_077df69837d34f1a9edbb1a2806e6b31(__D_reached_19630_new_19656, __D_bucket_19608_prev_19642, D, _lo_19628, _hi_19629, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _start_19607, __active_19643_alt_19721, finch_size(__D_reached_19630_new_19656, 0), finch_size(__D_reached_19630_new_19656, 1))
                        end
                    else
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_696bbf386c654a19b215f46fdc2f4ced(D, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, finch_size(D, 0), finch_size(D, 1))
                        __active_19643_size_19727 = glam_size(_active_19643, 0)
                        __active_19643_size_19728 = glam_size(_active_19643, 1)
                        ___D_reached_19630_new_19656_stored_19729 = glam_dimension_size(___D_reached_19630_new_19656_alt_19738, 0)
                        ___D_reached_19630_new_19656_stored_19730 = glam_dimension_size(___D_reached_19630_new_19656_alt_19738, 1)
                        __active_19643_est_19731 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19643_use_dense_19726 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_6ed220aab6d0419b863aea5465d84d6b(___D_reached_19630_new_19656_stored_19729, ___D_reached_19630_new_19656_stored_19730, __active_19643_size_19727, __active_19643_size_19728, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_est_19731, __active_19643_use_dense_19726)
                        ___D_reached_19630_new_19656_stored_19729 = glam_release!(___D_reached_19630_new_19656_stored_19729, glam_args)
                        ___D_reached_19630_new_19656_stored_19730 = glam_release!(___D_reached_19630_new_19656_stored_19730, glam_args)
                        __active_19643_est_19731 = glam_release!(__active_19643_est_19731, glam_args)
                        __active_19643_size_19727 = glam_release!(__active_19643_size_19727, glam_args)
                        __active_19643_size_19728 = glam_release!(__active_19643_size_19728, glam_args)
                        if __active_19643_use_dense_19726[]
                            __active_19643_nnz_count_19725 = glam_release!(__active_19643_nnz_count_19725, glam_args)
                            _active_19643 = glam_release!(_active_19643, glam_args)
                            _active_19643 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19630_new_19656_alt_19738, 0), finch_size(___D_reached_19630_new_19656_alt_19738, 1), ))
                            __active_19643_nnz_count_19725 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_nnz_count_19725, ) = kernel_9589bf7cdea2467a9e050707374c5579(___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, D, _lo_19628, _hi_19629, ___D_reached_19630_new_19656_in_dense_19741, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _start_19607, _active_19643, __active_19643_nnz_count_19725, finch_size(___D_reached_19630_new_19656_alt_19738, 0), finch_size(___D_reached_19630_new_19656_alt_19738, 1))
                            __active_19643_use_dense_19726 = glam_release!(__active_19643_use_dense_19726, glam_args)
                            __active_19643_stored_19732 = glam_nnz(_active_19643, __active_19643_nnz_count_19725, 0)
                            __active_19643_stored_19733 = glam_nnz(_active_19643, __active_19643_nnz_count_19725, 1)
                            __active_19643_size_19734 = glam_size(_active_19643, 0)
                            __active_19643_size_19735 = glam_size(_active_19643, 1)
                            __active_19643_use_dense_19726 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19643_to_sparse_19736 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_to_sparse_19736, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_5ee4d5e8cd5348fdb46d786f7e1eae2f(__active_19643_stored_19732, __active_19643_stored_19733, __active_19643_size_19734, __active_19643_size_19735, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_use_dense_19726, __active_19643_to_sparse_19736)
                            __active_19643_size_19734 = glam_release!(__active_19643_size_19734, glam_args)
                            __active_19643_size_19735 = glam_release!(__active_19643_size_19735, glam_args)
                            __active_19643_stored_19732 = glam_release!(__active_19643_stored_19732, glam_args)
                            __active_19643_stored_19733 = glam_release!(__active_19643_stored_19733, glam_args)
                            if __active_19643_to_sparse_19736[]
                                __active_19643_to_sparse_19736 = glam_release!(__active_19643_to_sparse_19736, glam_args)
                                __active_19643_alt_19721 = glam_release!(__active_19643_alt_19721, glam_args)
                                __active_19643_alt_19721 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19643, 0), finch_size(_active_19643, 1), ))
                                (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_b2a086d6de8a483cafd79055276588ce(_active_19643, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_alt_19721, finch_size(_active_19643, 0), finch_size(_active_19643, 1))
                            else
                                __active_19643_to_sparse_19736 = glam_release!(__active_19643_to_sparse_19736, glam_args)
                            end
                        else
                            __active_19643_alt_19721 = glam_release!(__active_19643_alt_19721, glam_args)
                            __active_19643_alt_19721 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19630_new_19656_alt_19738, 0), finch_size(___D_reached_19630_new_19656_alt_19738, 1), ))
                            (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_69a63161dc334f32bc4e0096e3d9d512(___D_reached_19630_new_19656_alt_19738, __D_bucket_19608_prev_19642, D, _lo_19628, _hi_19629, ___D_reached_19630_new_19656_in_dense_19741, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _start_19607, __active_19643_alt_19721, finch_size(___D_reached_19630_new_19656_alt_19738, 0), finch_size(___D_reached_19630_new_19656_alt_19738, 1))
                        end
                    end
                    __active_19643_in_dense_19724 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_in_dense_19724, __active_19643_use_dense_19726, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_15a334f584584f598f50eb1c167a9990(__active_19643_use_dense_19726, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_in_dense_19724)
                    if __active_19643_use_dense_19726[]
                        __active_19643_use_dense_19726 = glam_release!(__active_19643_use_dense_19726, glam_args)
                        _changed_19657 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_in_dense_19724, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _changed_19657, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_902ef1917a674640af5dc5a6b9db90ec(_active_19643, D, _lo_19628, _hi_19629, __D_bucket_19608_prev_19642, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_in_dense_19724, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _start_19607, _changed_19657, finch_size(_active_19643, 0), finch_size(_active_19643, 1))
                    else
                        __active_19643_use_dense_19726 = glam_release!(__active_19643_use_dense_19726, glam_args)
                        _changed_19657 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_bucket_19608_prev_19642, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_in_dense_19724, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _changed_19657, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_d9667f3cbe69458099aa1066364542d7(__active_19643_alt_19721, D, _lo_19628, _hi_19629, __D_bucket_19608_prev_19642, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_in_dense_19724, _G_H_19614, _G_L_19611, _active_19643, _bucket_19626, _delta_19606, _start_19607, _changed_19657, finch_size(__active_19643_alt_19721, 0), finch_size(__active_19643_alt_19721, 1))
                    end
                end
                _changed_19657 = glam_release!(_changed_19657, glam_args)
                __active_19643_in_alt_19737 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, __active_19643_in_alt_19737, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_57ef6a13703d4c4f85a65cc2a770feab(__active_19643_in_dense_19724, ___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_dense_19741, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __active_19643_in_alt_19737)
                __D_bucket_19608_prev_19642 = glam_release!(__D_bucket_19608_prev_19642, glam_args)
                __active_19643_in_dense_19724 = glam_release!(__active_19643_in_dense_19724, glam_args)
                __active_19643_nnz_count_19725 = glam_release!(__active_19643_nnz_count_19725, glam_args)
                _active_19643 = glam_release!(_active_19643, glam_args)
                if __active_19643_in_alt_19737[]
                    __active_19643_in_alt_19737 = glam_release!(__active_19643_in_alt_19737, glam_args)
                else
                    __active_19643_in_alt_19737 = glam_release!(__active_19643_in_alt_19737, glam_args)
                end
                ___D_reached_19630_new_19656_in_alt_19769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19630_new_19656_alt_19738, ___D_reached_19630_new_19656_in_alt_19769, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ) = kernel_ec70bf3366944dc5890132e295e4e2be(___D_reached_19630_new_19656_in_dense_19741, ___D_reached_19630_new_19656_alt_19738, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_in_alt_19769)
                ___D_reached_19630_new_19656_in_dense_19741 = glam_release!(___D_reached_19630_new_19656_in_dense_19741, glam_args)
                if ___D_reached_19630_new_19656_in_alt_19769[]
                    ___D_reached_19630_new_19656_in_alt_19769 = glam_release!(___D_reached_19630_new_19656_in_alt_19769, glam_args)
                    ___D_reached_19630_new_19656_nnz_count_19742 = glam_release!(___D_reached_19630_new_19656_nnz_count_19742, glam_args)
                    __D_reached_19630_new_19656 = glam_release!(__D_reached_19630_new_19656, glam_args)
                    __D_reached_19630_new_19656 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19630_new_19656_alt_19738, 0), finch_size(___D_reached_19630_new_19656_alt_19738, 1), ))
                    ___D_reached_19630_new_19656_nnz_count_19742 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (___D_reached_19630_new_19656_alt_19738, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, ___D_reached_19630_new_19656_nnz_count_19742, ) = kernel_f663d455d9684ac3914797b365f23a22(___D_reached_19630_new_19656_alt_19738, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _bucket_19626, _delta_19606, _hi_19629, _lo_19628, _start_19607, D, __D_reached_19630_new_19656, ___D_reached_19630_new_19656_nnz_count_19742, finch_size(___D_reached_19630_new_19656_alt_19738, 0), finch_size(___D_reached_19630_new_19656_alt_19738, 1))
                else
                    ___D_reached_19630_new_19656_in_alt_19769 = glam_release!(___D_reached_19630_new_19656_in_alt_19769, glam_args)
                end
                _D_bucket_19608 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_19633 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_19627 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19636 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19630_new_19656_alt_19738, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_H_19614, _G_L_19611, _bucket_19626, _condition_19636, _delta_19606, _start_19607, D, ) = kernel_c239566450cd41d1926f0cdf7fa35eac(D, _lo_19628, _hi_19629, _G_H_19614, _bucket_19626, _start_19607, _delta_19606, ___D_reached_19630_new_19656_alt_19738, __D_reached_19630_new_19656, __G_L_19611_stored_19749, __G_L_19611_stored_19762, __active_19643_alt_19721, _G_L_19611, _D_bucket_19608, _D_reached_heavy_19633, _remaining_19627, _condition_19636, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_19608 = glam_release!(_D_bucket_19608, glam_args)
                _D_reached_heavy_19633 = glam_release!(_D_reached_heavy_19633, glam_args)
                _hi_19629 = glam_release!(_hi_19629, glam_args)
                _lo_19628 = glam_release!(_lo_19628, glam_args)
                _remaining_19627 = glam_release!(_remaining_19627, glam_args)
            end
            _condition_19636 = glam_release!(_condition_19636, glam_args)
            ___D_reached_19630_new_19656_alt_19738 = glam_release!(___D_reached_19630_new_19656_alt_19738, glam_args)
            ___D_reached_19630_new_19656_nnz_count_19742 = glam_release!(___D_reached_19630_new_19656_nnz_count_19742, glam_args)
            __D_reached_19630_new_19656 = glam_release!(__D_reached_19630_new_19656, glam_args)
            __G_L_19611_stored_19749 = glam_release!(__G_L_19611_stored_19749, glam_args)
            __G_L_19611_stored_19762 = glam_release!(__G_L_19611_stored_19762, glam_args)
            __active_19643_alt_19721 = glam_release!(__active_19643_alt_19721, glam_args)
            _G_H_19614 = glam_release!(_G_H_19614, glam_args)
            _G_L_19611 = glam_release!(_G_L_19611, glam_args)
            _bucket_19626 = glam_release!(_bucket_19626, glam_args)
            _delta_19606 = glam_release!(_delta_19606, glam_args)
            _start_19607 = glam_release!(_start_19607, glam_args)
        end
    else
        _condition_19639 = glam_release!(_condition_19639, glam_args)
        _active_19647 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _D_prev_19646 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        __active_19647_nnz_count_19774 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_D_prev_19646, _active_19647, D, D_new, G, __active_19647_nnz_count_19774, ) = kernel_9b32bc34ca584b6d8ea44067726017ef(D, D_new, G, _active_19647, _D_prev_19646, __active_19647_nnz_count_19774, finch_size(D, 0), finch_size(D, 1))
        _init_arg_19670 = glam_size(D_new, 0)
        _init_arg_19671 = glam_size(D_new, 1)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_19664 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19670[]) * Int(_init_arg_19671[]))), Int(_init_arg_19671[])), Int(_init_arg_19670[])))
        _init_arg_19670 = glam_release!(_init_arg_19670, glam_args)
        _init_arg_19671 = glam_release!(_init_arg_19671, glam_args)
        __D_new_new_19664_nnz_count_19793 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_19665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_new_new_19664, _D_prev_19646, _active_19647, _changed_19665, D, G, ) = kernel_38fe92ecf5df4159909d8e075c4f2ea8(_D_new_new_19664, _D_prev_19646, _active_19647, D, G, _changed_19665)
        _init_arg_19771 = glam_size(_active_19647, 0)
        _init_arg_19772 = glam_size(_active_19647, 1)
        __active_19647_alt_19770 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19771[]) * Int(_init_arg_19772[]))), Int(_init_arg_19772[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19771[]) + 1)), zeros(Bool, Int(_init_arg_19771[]) * Int(_init_arg_19772[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19771[])))
        _init_arg_19771 = glam_release!(_init_arg_19771, glam_args)
        _init_arg_19772 = glam_release!(_init_arg_19772, glam_args)
        __active_19647_in_dense_19773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_19647_alt_19770, __active_19647_in_dense_19773, _D_new_new_19664, _D_prev_19646, _active_19647, _changed_19665, D, G, ) = kernel_215d9c19a01e412bb49942f02969c626(__active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _active_19647, _changed_19665, D, G, __active_19647_in_dense_19773)
        _init_arg_19790 = glam_size(_D_new_new_19664, 0)
        _init_arg_19791 = glam_size(_D_new_new_19664, 1)
        __D_new_new_19664_alt_19789 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19790[]) * Int(_init_arg_19791[]))), Int(_init_arg_19791[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19790[]) + 1)), zeros(Bool, Int(_init_arg_19790[]) * Int(_init_arg_19791[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19790[])))
        _init_arg_19790 = glam_release!(_init_arg_19790, glam_args)
        _init_arg_19791 = glam_release!(_init_arg_19791, glam_args)
        __D_new_new_19664_in_dense_19792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_in_dense_19773, _D_new_new_19664, _D_prev_19646, _active_19647, _changed_19665, D, G, ) = kernel_de36d8160d1f4f48a361c6daa6ce2c74(__D_new_new_19664_alt_19789, __active_19647_alt_19770, __active_19647_in_dense_19773, _D_new_new_19664, _D_prev_19646, _active_19647, _changed_19665, D, G, __D_new_new_19664_in_dense_19792)
        _G_stored_19800 = glam_dimension_size(G, 1)
        _G_stored_19813 = glam_dimension_size(G, 1)
        while _changed_19665[]
            _changed_19665 = glam_release!(_changed_19665, glam_args)
            __D_new_new_19664_in_dense_19792 = glam_release!(__D_new_new_19664_in_dense_19792, glam_args)
            if __active_19647_in_dense_19773[]
                __active_19647_in_dense_19773 = glam_release!(__active_19647_in_dense_19773, glam_args)
                __D_new_new_19664_size_19795 = glam_size(_D_new_new_19664, 0)
                __D_new_new_19664_size_19796 = glam_size(_D_new_new_19664, 1)
                __active_19647_stored_19797 = glam_nnz(_active_19647, __active_19647_nnz_count_19774, 0)
                __active_19647_stored_19798 = glam_nnz(_active_19647, __active_19647_nnz_count_19774, 1)
                _G_size_19799 = glam_size(G, 0)
                __D_new_new_19664_est_19801 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_19664_use_dense_19794 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19664_alt_19789, __D_new_new_19664_use_dense_19794, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_c5c855b3c2c6467a82cc454642ac6c51(__active_19647_stored_19797, __active_19647_stored_19798, _G_size_19799, _G_stored_19800, __D_new_new_19664_size_19795, __D_new_new_19664_size_19796, __D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_est_19801, __D_new_new_19664_use_dense_19794)
                __D_new_new_19664_est_19801 = glam_release!(__D_new_new_19664_est_19801, glam_args)
                __D_new_new_19664_size_19795 = glam_release!(__D_new_new_19664_size_19795, glam_args)
                __D_new_new_19664_size_19796 = glam_release!(__D_new_new_19664_size_19796, glam_args)
                __active_19647_stored_19797 = glam_release!(__active_19647_stored_19797, glam_args)
                __active_19647_stored_19798 = glam_release!(__active_19647_stored_19798, glam_args)
                _G_size_19799 = glam_release!(_G_size_19799, glam_args)
                if __D_new_new_19664_use_dense_19794[]
                    __D_new_new_19664_nnz_count_19793 = glam_release!(__D_new_new_19664_nnz_count_19793, glam_args)
                    _D_new_new_19664 = glam_release!(_D_new_new_19664, glam_args)
                    _D_new_new_19664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19647, 0), finch_size(G, 1), ))
                    __D_new_new_19664_nnz_count_19793 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_nnz_count_19793, ) = kernel_ecee008c34694a4fb1fb9381e1b383d2(_active_19647, G, __D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_prev_19646, _G_stored_19800, _G_stored_19813, D, _D_new_new_19664, __D_new_new_19664_nnz_count_19793, finch_size(_active_19647, 0), finch_size(_active_19647, 1), finch_size(G, 1))
                    __D_new_new_19664_use_dense_19794 = glam_release!(__D_new_new_19664_use_dense_19794, glam_args)
                    __D_new_new_19664_stored_19802 = glam_nnz(_D_new_new_19664, __D_new_new_19664_nnz_count_19793, 0)
                    __D_new_new_19664_stored_19803 = glam_nnz(_D_new_new_19664, __D_new_new_19664_nnz_count_19793, 1)
                    __D_new_new_19664_size_19804 = glam_size(_D_new_new_19664, 0)
                    __D_new_new_19664_size_19805 = glam_size(_D_new_new_19664, 1)
                    __D_new_new_19664_use_dense_19794 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_19664_to_sparse_19806 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_to_sparse_19806, __D_new_new_19664_use_dense_19794, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_28f972ca7f6043d0a4ac2c2f27a99e66(__D_new_new_19664_stored_19802, __D_new_new_19664_stored_19803, __D_new_new_19664_size_19804, __D_new_new_19664_size_19805, __D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_use_dense_19794, __D_new_new_19664_to_sparse_19806)
                    __D_new_new_19664_size_19804 = glam_release!(__D_new_new_19664_size_19804, glam_args)
                    __D_new_new_19664_size_19805 = glam_release!(__D_new_new_19664_size_19805, glam_args)
                    __D_new_new_19664_stored_19802 = glam_release!(__D_new_new_19664_stored_19802, glam_args)
                    __D_new_new_19664_stored_19803 = glam_release!(__D_new_new_19664_stored_19803, glam_args)
                    if __D_new_new_19664_to_sparse_19806[]
                        __D_new_new_19664_to_sparse_19806 = glam_release!(__D_new_new_19664_to_sparse_19806, glam_args)
                        __D_new_new_19664_alt_19789 = glam_release!(__D_new_new_19664_alt_19789, glam_args)
                        __D_new_new_19664_alt_19789 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19664, 0), finch_size(_D_new_new_19664, 1), ))
                        (__D_new_new_19664_alt_19789, __D_new_new_19664_use_dense_19794, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_d98ef170aaee41739b9894c7304f0563(_D_new_new_19664, __D_new_new_19664_use_dense_19794, __active_19647_alt_19770, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_alt_19789, finch_size(_D_new_new_19664, 0), finch_size(_D_new_new_19664, 1))
                    else
                        __D_new_new_19664_to_sparse_19806 = glam_release!(__D_new_new_19664_to_sparse_19806, glam_args)
                    end
                else
                    __D_new_new_19664_alt_19789 = glam_release!(__D_new_new_19664_alt_19789, glam_args)
                    __D_new_new_19664_alt_19789 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19647, 0), finch_size(G, 1), ))
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_use_dense_19794, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_abf89149196348bc8bba636b2bf2b85b(_active_19647, G, __D_new_new_19664_use_dense_19794, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, D, __D_new_new_19664_alt_19789, finch_size(_active_19647, 0), finch_size(_active_19647, 1), finch_size(G, 1))
                end
                __D_new_new_19664_in_dense_19792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_73cf4b3737bf4e078dcc0c2840bec003(__D_new_new_19664_use_dense_19794, __D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_in_dense_19792)
                __D_new_new_19664_use_dense_19794 = glam_release!(__D_new_new_19664_use_dense_19794, glam_args)
            else
                __active_19647_in_dense_19773 = glam_release!(__active_19647_in_dense_19773, glam_args)
                __D_new_new_19664_size_19808 = glam_size(_D_new_new_19664, 0)
                __D_new_new_19664_size_19809 = glam_size(_D_new_new_19664, 1)
                ___active_19647_alt_19770_size_19810 = glam_size(__active_19647_alt_19770, 0)
                ___active_19647_alt_19770_stored_19811 = glam_dimension_size(__active_19647_alt_19770, 1)
                _G_size_19812 = glam_size(G, 0)
                __D_new_new_19664_est_19814 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_19664_use_dense_19807 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19664_alt_19789, __D_new_new_19664_use_dense_19807, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_cf3d62ca72e94fcdbf0f9b166e81f721(___active_19647_alt_19770_size_19810, ___active_19647_alt_19770_stored_19811, _G_size_19812, _G_stored_19813, __D_new_new_19664_size_19808, __D_new_new_19664_size_19809, __D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _active_19647, D, G, __D_new_new_19664_est_19814, __D_new_new_19664_use_dense_19807)
                ___active_19647_alt_19770_size_19810 = glam_release!(___active_19647_alt_19770_size_19810, glam_args)
                ___active_19647_alt_19770_stored_19811 = glam_release!(___active_19647_alt_19770_stored_19811, glam_args)
                __D_new_new_19664_est_19814 = glam_release!(__D_new_new_19664_est_19814, glam_args)
                __D_new_new_19664_size_19808 = glam_release!(__D_new_new_19664_size_19808, glam_args)
                __D_new_new_19664_size_19809 = glam_release!(__D_new_new_19664_size_19809, glam_args)
                _G_size_19812 = glam_release!(_G_size_19812, glam_args)
                if __D_new_new_19664_use_dense_19807[]
                    __D_new_new_19664_nnz_count_19793 = glam_release!(__D_new_new_19664_nnz_count_19793, glam_args)
                    _D_new_new_19664 = glam_release!(_D_new_new_19664, glam_args)
                    _D_new_new_19664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19647_alt_19770, 0), finch_size(G, 1), ))
                    __D_new_new_19664_nnz_count_19793 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_nnz_count_19793, ) = kernel_af5ab75454b742469dcd73a5647a4095(__active_19647_alt_19770, G, __D_new_new_19664_alt_19789, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, _D_new_new_19664, __D_new_new_19664_nnz_count_19793, finch_size(__active_19647_alt_19770, 0), finch_size(__active_19647_alt_19770, 1), finch_size(G, 1))
                    __D_new_new_19664_use_dense_19807 = glam_release!(__D_new_new_19664_use_dense_19807, glam_args)
                    __D_new_new_19664_stored_19815 = glam_nnz(_D_new_new_19664, __D_new_new_19664_nnz_count_19793, 0)
                    __D_new_new_19664_stored_19816 = glam_nnz(_D_new_new_19664, __D_new_new_19664_nnz_count_19793, 1)
                    __D_new_new_19664_size_19817 = glam_size(_D_new_new_19664, 0)
                    __D_new_new_19664_size_19818 = glam_size(_D_new_new_19664, 1)
                    __D_new_new_19664_use_dense_19807 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_19664_to_sparse_19819 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_to_sparse_19819, __D_new_new_19664_use_dense_19807, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_28f972ca7f6043d0a4ac2c2f27a99e66(__D_new_new_19664_stored_19815, __D_new_new_19664_stored_19816, __D_new_new_19664_size_19817, __D_new_new_19664_size_19818, __D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_use_dense_19807, __D_new_new_19664_to_sparse_19819)
                    __D_new_new_19664_size_19817 = glam_release!(__D_new_new_19664_size_19817, glam_args)
                    __D_new_new_19664_size_19818 = glam_release!(__D_new_new_19664_size_19818, glam_args)
                    __D_new_new_19664_stored_19815 = glam_release!(__D_new_new_19664_stored_19815, glam_args)
                    __D_new_new_19664_stored_19816 = glam_release!(__D_new_new_19664_stored_19816, glam_args)
                    if __D_new_new_19664_to_sparse_19819[]
                        __D_new_new_19664_to_sparse_19819 = glam_release!(__D_new_new_19664_to_sparse_19819, glam_args)
                        __D_new_new_19664_alt_19789 = glam_release!(__D_new_new_19664_alt_19789, glam_args)
                        __D_new_new_19664_alt_19789 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19664, 0), finch_size(_D_new_new_19664, 1), ))
                        (__D_new_new_19664_alt_19789, __D_new_new_19664_use_dense_19807, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_d98ef170aaee41739b9894c7304f0563(_D_new_new_19664, __D_new_new_19664_use_dense_19807, __active_19647_alt_19770, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_alt_19789, finch_size(_D_new_new_19664, 0), finch_size(_D_new_new_19664, 1))
                    else
                        __D_new_new_19664_to_sparse_19819 = glam_release!(__D_new_new_19664_to_sparse_19819, glam_args)
                    end
                else
                    __D_new_new_19664_alt_19789 = glam_release!(__D_new_new_19664_alt_19789, glam_args)
                    __D_new_new_19664_alt_19789 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19647_alt_19770, 0), finch_size(G, 1), ))
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_use_dense_19807, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_0d7e7ac063ff41789a52b845a702b37f(__active_19647_alt_19770, G, __D_new_new_19664_use_dense_19807, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, __D_new_new_19664_alt_19789, finch_size(__active_19647_alt_19770, 0), finch_size(__active_19647_alt_19770, 1), finch_size(G, 1))
                end
                __D_new_new_19664_in_dense_19792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_73cf4b3737bf4e078dcc0c2840bec003(__D_new_new_19664_use_dense_19807, __D_new_new_19664_alt_19789, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __D_new_new_19664_in_dense_19792)
                __D_new_new_19664_use_dense_19807 = glam_release!(__D_new_new_19664_use_dense_19807, glam_args)
            end
            if __D_new_new_19664_in_dense_19792[]
                (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_6b3eea50c56c45fe914cbc8db76b9347(D, _D_new_new_19664, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, G, finch_size(D, 0), finch_size(D, 1))
                __active_19647_size_19776 = glam_size(_active_19647, 0)
                __active_19647_size_19777 = glam_size(_active_19647, 1)
                _D_stored_19778 = glam_dimension_size(D, 0)
                _D_stored_19779 = glam_dimension_size(D, 1)
                __D_new_new_19664_stored_19780 = glam_nnz(_D_new_new_19664, __D_new_new_19664_nnz_count_19793, 0)
                __D_new_new_19664_stored_19781 = glam_nnz(_D_new_new_19664, __D_new_new_19664_nnz_count_19793, 1)
                __active_19647_est_19782 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19647_use_dense_19775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_23e81364448749e6b7fee7af0313cf24(_D_stored_19778, _D_stored_19779, __D_new_new_19664_stored_19780, __D_new_new_19664_stored_19781, __active_19647_size_19776, __active_19647_size_19777, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __active_19647_est_19782, __active_19647_use_dense_19775)
                __D_new_new_19664_stored_19780 = glam_release!(__D_new_new_19664_stored_19780, glam_args)
                __D_new_new_19664_stored_19781 = glam_release!(__D_new_new_19664_stored_19781, glam_args)
                __active_19647_est_19782 = glam_release!(__active_19647_est_19782, glam_args)
                __active_19647_size_19776 = glam_release!(__active_19647_size_19776, glam_args)
                __active_19647_size_19777 = glam_release!(__active_19647_size_19777, glam_args)
                _D_stored_19778 = glam_release!(_D_stored_19778, glam_args)
                _D_stored_19779 = glam_release!(_D_stored_19779, glam_args)
                if __active_19647_use_dense_19775[]
                    __active_19647_nnz_count_19774 = glam_release!(__active_19647_nnz_count_19774, glam_args)
                    _active_19647 = glam_release!(_active_19647, glam_args)
                    _active_19647 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_19664, 0), finch_size(_D_new_new_19664, 1), ))
                    __active_19647_nnz_count_19774 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __active_19647_nnz_count_19774, ) = kernel_1e795cf2c94745a88f6eb70365ba5d8d(_D_new_new_19664, _D_prev_19646, D, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _G_stored_19800, _G_stored_19813, G, _active_19647, __active_19647_nnz_count_19774, finch_size(_D_new_new_19664, 0), finch_size(_D_new_new_19664, 1))
                    __active_19647_use_dense_19775 = glam_release!(__active_19647_use_dense_19775, glam_args)
                    __active_19647_stored_19783 = glam_nnz(_active_19647, __active_19647_nnz_count_19774, 0)
                    __active_19647_stored_19784 = glam_nnz(_active_19647, __active_19647_nnz_count_19774, 1)
                    __active_19647_size_19785 = glam_size(_active_19647, 0)
                    __active_19647_size_19786 = glam_size(_active_19647, 1)
                    __active_19647_use_dense_19775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_19647_to_sparse_19787 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_to_sparse_19787, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_43fd694a5ec54ebea52de2927d698ca9(__active_19647_stored_19783, __active_19647_stored_19784, __active_19647_size_19785, __active_19647_size_19786, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __active_19647_use_dense_19775, __active_19647_to_sparse_19787)
                    __active_19647_size_19785 = glam_release!(__active_19647_size_19785, glam_args)
                    __active_19647_size_19786 = glam_release!(__active_19647_size_19786, glam_args)
                    __active_19647_stored_19783 = glam_release!(__active_19647_stored_19783, glam_args)
                    __active_19647_stored_19784 = glam_release!(__active_19647_stored_19784, glam_args)
                    if __active_19647_to_sparse_19787[]
                        __active_19647_to_sparse_19787 = glam_release!(__active_19647_to_sparse_19787, glam_args)
                        __active_19647_alt_19770 = glam_release!(__active_19647_alt_19770, glam_args)
                        __active_19647_alt_19770 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19647, 0), finch_size(_active_19647, 1), ))
                        (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_50fa8cbff6d44d2fb99b77a635bf75ce(_active_19647, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, D, G, __active_19647_alt_19770, finch_size(_active_19647, 0), finch_size(_active_19647, 1))
                    else
                        __active_19647_to_sparse_19787 = glam_release!(__active_19647_to_sparse_19787, glam_args)
                    end
                else
                    __active_19647_alt_19770 = glam_release!(__active_19647_alt_19770, glam_args)
                    __active_19647_alt_19770 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19664, 0), finch_size(_D_new_new_19664, 1), ))
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_41ccca1edcb74f10b94d28b8c94d90ff(_D_new_new_19664, _D_prev_19646, D, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_use_dense_19775, _G_stored_19800, _G_stored_19813, _active_19647, G, __active_19647_alt_19770, finch_size(_D_new_new_19664, 0), finch_size(_D_new_new_19664, 1))
                end
            else
                (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_e66ff356f1a14f2c8f1e18f88cbd8e71(D, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, G, finch_size(D, 0), finch_size(D, 1))
                __active_19647_size_19776 = glam_size(_active_19647, 0)
                __active_19647_size_19777 = glam_size(_active_19647, 1)
                _D_stored_19778 = glam_dimension_size(D, 0)
                _D_stored_19779 = glam_dimension_size(D, 1)
                __D_new_new_19664_stored_19780 = glam_dimension_size(__D_new_new_19664_alt_19789, 0)
                __D_new_new_19664_stored_19781 = glam_dimension_size(__D_new_new_19664_alt_19789, 1)
                __active_19647_est_19782 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19647_use_dense_19775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_23e81364448749e6b7fee7af0313cf24(_D_stored_19778, _D_stored_19779, __D_new_new_19664_stored_19780, __D_new_new_19664_stored_19781, __active_19647_size_19776, __active_19647_size_19777, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __active_19647_est_19782, __active_19647_use_dense_19775)
                __D_new_new_19664_stored_19780 = glam_release!(__D_new_new_19664_stored_19780, glam_args)
                __D_new_new_19664_stored_19781 = glam_release!(__D_new_new_19664_stored_19781, glam_args)
                __active_19647_est_19782 = glam_release!(__active_19647_est_19782, glam_args)
                __active_19647_size_19776 = glam_release!(__active_19647_size_19776, glam_args)
                __active_19647_size_19777 = glam_release!(__active_19647_size_19777, glam_args)
                _D_stored_19778 = glam_release!(_D_stored_19778, glam_args)
                _D_stored_19779 = glam_release!(_D_stored_19779, glam_args)
                if __active_19647_use_dense_19775[]
                    __active_19647_nnz_count_19774 = glam_release!(__active_19647_nnz_count_19774, glam_args)
                    _active_19647 = glam_release!(_active_19647, glam_args)
                    _active_19647 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_19664_alt_19789, 0), finch_size(__D_new_new_19664_alt_19789, 1), ))
                    __active_19647_nnz_count_19774 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __active_19647_nnz_count_19774, ) = kernel_50075fbc754a478587e526b54c075a93(__D_new_new_19664_alt_19789, _D_prev_19646, D, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _G_stored_19800, _G_stored_19813, G, _active_19647, __active_19647_nnz_count_19774, finch_size(__D_new_new_19664_alt_19789, 0), finch_size(__D_new_new_19664_alt_19789, 1))
                    __active_19647_use_dense_19775 = glam_release!(__active_19647_use_dense_19775, glam_args)
                    __active_19647_stored_19783 = glam_nnz(_active_19647, __active_19647_nnz_count_19774, 0)
                    __active_19647_stored_19784 = glam_nnz(_active_19647, __active_19647_nnz_count_19774, 1)
                    __active_19647_size_19785 = glam_size(_active_19647, 0)
                    __active_19647_size_19786 = glam_size(_active_19647, 1)
                    __active_19647_use_dense_19775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_19647_to_sparse_19787 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_to_sparse_19787, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_43fd694a5ec54ebea52de2927d698ca9(__active_19647_stored_19783, __active_19647_stored_19784, __active_19647_size_19785, __active_19647_size_19786, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __active_19647_use_dense_19775, __active_19647_to_sparse_19787)
                    __active_19647_size_19785 = glam_release!(__active_19647_size_19785, glam_args)
                    __active_19647_size_19786 = glam_release!(__active_19647_size_19786, glam_args)
                    __active_19647_stored_19783 = glam_release!(__active_19647_stored_19783, glam_args)
                    __active_19647_stored_19784 = glam_release!(__active_19647_stored_19784, glam_args)
                    if __active_19647_to_sparse_19787[]
                        __active_19647_to_sparse_19787 = glam_release!(__active_19647_to_sparse_19787, glam_args)
                        __active_19647_alt_19770 = glam_release!(__active_19647_alt_19770, glam_args)
                        __active_19647_alt_19770 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19647, 0), finch_size(_active_19647, 1), ))
                        (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_50fa8cbff6d44d2fb99b77a635bf75ce(_active_19647, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, D, G, __active_19647_alt_19770, finch_size(_active_19647, 0), finch_size(_active_19647, 1))
                    else
                        __active_19647_to_sparse_19787 = glam_release!(__active_19647_to_sparse_19787, glam_args)
                    end
                else
                    __active_19647_alt_19770 = glam_release!(__active_19647_alt_19770, glam_args)
                    __active_19647_alt_19770 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_19664_alt_19789, 0), finch_size(__D_new_new_19664_alt_19789, 1), ))
                    (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_091f710019ba41ebaabd295d343d848a(__D_new_new_19664_alt_19789, _D_prev_19646, D, __D_new_new_19664_in_dense_19792, __active_19647_use_dense_19775, _D_new_new_19664, _G_stored_19800, _G_stored_19813, _active_19647, G, __active_19647_alt_19770, finch_size(__D_new_new_19664_alt_19789, 0), finch_size(__D_new_new_19664_alt_19789, 1))
                end
            end
            __active_19647_in_dense_19773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_in_dense_19773, __active_19647_use_dense_19775, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, ) = kernel_e4e8e7172f0146b9948ea7e587ecc309(__active_19647_use_dense_19775, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, D, G, __active_19647_in_dense_19773)
            if __active_19647_use_dense_19775[]
                __active_19647_use_dense_19775 = glam_release!(__active_19647_use_dense_19775, glam_args)
                _changed_19665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_in_dense_19773, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, _changed_19665, D, G, ) = kernel_18f1a2354e284a8686c8d05d42c38167(_active_19647, D, _D_prev_19646, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_in_dense_19773, _D_new_new_19664, _G_stored_19800, _G_stored_19813, G, _changed_19665, finch_size(_active_19647, 0), finch_size(_active_19647, 1))
            else
                __active_19647_use_dense_19775 = glam_release!(__active_19647_use_dense_19775, glam_args)
                _changed_19665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_alt_19770, __active_19647_in_dense_19773, _D_new_new_19664, _D_prev_19646, _G_stored_19800, _G_stored_19813, _active_19647, _changed_19665, D, G, ) = kernel_be9270ae339c43348facf0de667a1cde(__active_19647_alt_19770, D, _D_prev_19646, __D_new_new_19664_alt_19789, __D_new_new_19664_in_dense_19792, __active_19647_in_dense_19773, _D_new_new_19664, _G_stored_19800, _G_stored_19813, _active_19647, G, _changed_19665, finch_size(__active_19647_alt_19770, 0), finch_size(__active_19647_alt_19770, 1))
            end
        end
        _changed_19665 = glam_release!(_changed_19665, glam_args)
        __active_19647_in_alt_19788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19664_in_dense_19792, __active_19647_in_alt_19788, D, ) = kernel_3cdcd8d2af8a483fafe743ec4df29bec(__active_19647_in_dense_19773, __D_new_new_19664_in_dense_19792, D, __active_19647_in_alt_19788)
        __D_new_new_19664_alt_19789 = glam_release!(__D_new_new_19664_alt_19789, glam_args)
        __D_new_new_19664_nnz_count_19793 = glam_release!(__D_new_new_19664_nnz_count_19793, glam_args)
        __active_19647_alt_19770 = glam_release!(__active_19647_alt_19770, glam_args)
        __active_19647_in_dense_19773 = glam_release!(__active_19647_in_dense_19773, glam_args)
        __active_19647_nnz_count_19774 = glam_release!(__active_19647_nnz_count_19774, glam_args)
        _D_new_new_19664 = glam_release!(_D_new_new_19664, glam_args)
        _D_prev_19646 = glam_release!(_D_prev_19646, glam_args)
        _G_stored_19800 = glam_release!(_G_stored_19800, glam_args)
        _G_stored_19813 = glam_release!(_G_stored_19813, glam_args)
        _active_19647 = glam_release!(_active_19647, glam_args)
        if __active_19647_in_alt_19788[]
            __active_19647_in_alt_19788 = glam_release!(__active_19647_in_alt_19788, glam_args)
        else
            __active_19647_in_alt_19788 = glam_release!(__active_19647_in_alt_19788, glam_args)
        end
        __D_new_new_19664_in_alt_19820 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19664_in_alt_19820, D, ) = kernel_3bfd96c7dc7743dbb2448054f132a234(__D_new_new_19664_in_dense_19792, D, __D_new_new_19664_in_alt_19820)
        __D_new_new_19664_in_dense_19792 = glam_release!(__D_new_new_19664_in_dense_19792, glam_args)
        if __D_new_new_19664_in_alt_19820[]
            __D_new_new_19664_in_alt_19820 = glam_release!(__D_new_new_19664_in_alt_19820, glam_args)
        else
            __D_new_new_19664_in_alt_19820 = glam_release!(__D_new_new_19664_in_alt_19820, glam_args)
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
