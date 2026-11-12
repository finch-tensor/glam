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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19662 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19663 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#19663, D, D_new, G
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
    Finch.@finch_kernel function kernel_34572e033aa9470ca86224726b90dfe6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

function kernel_34572e033aa9470ca86224726b90dfe6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_34572e033aa9470ca86224726b90dfe6_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: #delta#19630, #start#19631, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = 1
        v5 = 1
    Finch.@finch_kernel function kernel_5dea984b859440438cae611bd65b41cc_scalars(v0,v1,v2,v3,v4,v5)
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

function kernel_5dea984b859440438cae611bd65b41cc(v0, v1, v2, v3, v4, v5)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_results = kernel_5dea984b859440438cae611bd65b41cc_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#19632 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19633 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19634 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19641 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19661 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19632, #condition#19661, #delta#19630, #init_arg#19633, #init_arg#19634, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_443c8b1c4aa242e39d94cc9dbac20a4d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_443c8b1c4aa242e39d94cc9dbac20a4d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{true, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_443c8b1c4aa242e39d94cc9dbac20a4d_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #D_bucket#19632 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19646 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19643 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19649 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19632, #D_reached#19646, #bucket#19642, #condition#19649, #delta#19630, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_6d42222979714a629630abf0f833773b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

function kernel_6d42222979714a629630abf0f833773b(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_6d42222979714a629630abf0f833773b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19673 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19665_in_dense#19699 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19665_nnz_count#19700 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_in_dense#19699, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #changed#19673, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G, ##active#19665_nnz_count#19700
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
    Finch.@finch_kernel function kernel_f76e6aaaa63d47368316dc9c1ff88b5c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_f76e6aaaa63d47368316dc9c1ff88b5c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_f76e6aaaa63d47368316dc9c1ff88b5c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
# arguments: ##active#19665_stored#19721 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_stored#19722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19723 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_size#19719 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_size#19720 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_est#19725 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_use_dense#19718 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_use_dense#19718, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_a24f40e8642042f39f20115bf3733bae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_a24f40e8642042f39f20115bf3733bae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_a24f40e8642042f39f20115bf3733bae_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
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
# arguments: #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_nnz_count#19717 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19646_new#19672_alt#19713, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G, ###D_reached#19646_new#19672_nnz_count#19717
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
    Finch.@finch_kernel function kernel_7f40a531d7924a40b1ba9cfadae028f7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_7f40a531d7924a40b1ba9cfadae028f7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_7f40a531d7924a40b1ba9cfadae028f7_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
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
# arguments: ###D_reached#19646_new#19672_stored#19726 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_stored#19727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_size#19728 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_size#19729 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_use_dense#19718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19646_new#19672_to_sparse#19730 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_to_sparse#19730, ###D_reached#19646_new#19672_use_dense#19718, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_692f2f4dfb5d4aaba95f4ccab52572a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v4,v19,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_692f2f4dfb5d4aaba95f4ccab52572a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_692f2f4dfb5d4aaba95f4ccab52572a5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_use_dense#19718 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_use_dense#19718, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_e91f1b9510a5482990981b008bd3180d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_e91f1b9510a5482990981b008bd3180d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_e91f1b9510a5482990981b008bd3180d_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, v16)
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
# arguments: #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_use_dense#19718 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_use_dense#19718, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_a38461041844483daa7427aa617159a1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_a38461041844483daa7427aa617159a1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_a38461041844483daa7427aa617159a1_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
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
# arguments: ###D_reached#19646_new#19672_use_dense#19718 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_220b56ac83d44d50980dac99c692173a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_220b56ac83d44d50980dac99c692173a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_220b56ac83d44d50980dac99c692173a_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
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
# arguments: ###active#19665_alt#19696_size#19734 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19665_alt#19696_stored#19735 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19736 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_size#19732 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_size#19733 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_est#19738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_use_dense#19731 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_use_dense#19731, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_078cc937a1734bc7b02d59fb12e93cc5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v10,v3,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_078cc937a1734bc7b02d59fb12e93cc5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_078cc937a1734bc7b02d59fb12e93cc5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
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
# arguments: ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_nnz_count#19717 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19646_new#19672_alt#19713, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G, ###D_reached#19646_new#19672_nnz_count#19717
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
    Finch.@finch_kernel function kernel_ae8333b8e8ef4ad3a97e14b646a0faef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_ae8333b8e8ef4ad3a97e14b646a0faef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_ae8333b8e8ef4ad3a97e14b646a0faef_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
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
# arguments: ###D_reached#19646_new#19672_stored#19739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_stored#19740 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_size#19741 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_size#19742 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_use_dense#19731 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19646_new#19672_to_sparse#19743 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_to_sparse#19743, ###D_reached#19646_new#19672_use_dense#19731, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
# reuses kernel_692f2f4dfb5d4aaba95f4ccab52572a5

# block kernel 14
# arguments: ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_use_dense#19731 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_use_dense#19731, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
# reuses kernel_e91f1b9510a5482990981b008bd3180d

# block kernel 15
# arguments: ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_use_dense#19731 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_use_dense#19731, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_093e167246114dd2b6cf2b3e0e6c49c7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_093e167246114dd2b6cf2b3e0e6c49c7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_093e167246114dd2b6cf2b3e0e6c49c7_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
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
# arguments: ###D_reached#19646_new#19672_use_dense#19731 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
# reuses kernel_220b56ac83d44d50980dac99c692173a

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_6b8ecb33bfbd4cf58278b37a21ba4ba0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_6b8ecb33bfbd4cf58278b37a21ba4ba0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_6b8ecb33bfbd4cf58278b37a21ba4ba0_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: ###D_reached#19646_new#19672_stored#19704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_stored#19705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_size#19702 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19665_size#19703 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_est#19706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_8fe6b85c7b3d4897b7221bf5764917ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_8fe6b85c7b3d4897b7221bf5764917ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_8fe6b85c7b3d4897b7221bf5764917ce_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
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
# arguments: ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_nnz_count#19700 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G, ##active#19665_nnz_count#19700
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
    Finch.@finch_kernel function kernel_95ea3d60b08c42d59d2afd0f8bce4f0d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_95ea3d60b08c42d59d2afd0f8bce4f0d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_95ea3d60b08c42d59d2afd0f8bce4f0d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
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
# arguments: ##active#19665_stored#19707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_stored#19708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_size#19709 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19665_size#19710 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19665_to_sparse#19711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_to_sparse#19711, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_f16a0351c0b848afac1f4e5f4c5b899b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v8,v20,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_f16a0351c0b848afac1f4e5f4c5b899b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_f16a0351c0b848afac1f4e5f4c5b899b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, v18, glam_s_v19, glam_s_v20)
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
# arguments: #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_ed87271642714c228766329427aa9d8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_ed87271642714c228766329427aa9d8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_ed87271642714c228766329427aa9d8c_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17)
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
# arguments: ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_34e8674933a7449182ebb1011792a9ef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_34e8674933a7449182ebb1011792a9ef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_34e8674933a7449182ebb1011792a9ef_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_bdfd0351c60343359cc92c59c1494987_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_bdfd0351c60343359cc92c59c1494987(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_bdfd0351c60343359cc92c59c1494987_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: ###D_reached#19646_new#19672_stored#19704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_stored#19705 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_size#19702 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19665_size#19703 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_est#19706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
# reuses kernel_8fe6b85c7b3d4897b7221bf5764917ce

# block kernel 25
# arguments: ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_nnz_count#19700 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G, ##active#19665_nnz_count#19700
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
    Finch.@finch_kernel function kernel_5bfdf1ff87a1470b8b16adac283098f7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_5bfdf1ff87a1470b8b16adac283098f7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_5bfdf1ff87a1470b8b16adac283098f7_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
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
# arguments: ##active#19665_stored#19707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_stored#19708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19665_size#19709 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19665_size#19710 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19665_to_sparse#19711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_to_sparse#19711, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
# reuses kernel_f16a0351c0b848afac1f4e5f4c5b899b

# block kernel 27
# arguments: #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
# reuses kernel_ed87271642714c228766329427aa9d8c

# block kernel 28
# arguments: ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_164569ca31054d0280cccc51660989a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_164569ca31054d0280cccc51660989a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_164569ca31054d0280cccc51660989a5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
# arguments: ##active#19665_use_dense#19701 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_in_dense#19699 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_in_dense#19699, ##active#19665_use_dense#19701, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_4e8f944661814569a6d08d59c9d6288c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_4e8f944661814569a6d08d59c9d6288c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_4e8f944661814569a6d08d59c9d6288c_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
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
# arguments: #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_in_dense#19699 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19673 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_in_dense#19699, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #changed#19673, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_5b8ca4b9f84841fca0b96c0ca8ff9433_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_5b8ca4b9f84841fca0b96c0ca8ff9433(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_5b8ca4b9f84841fca0b96c0ca8ff9433_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19632_prev#19664 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_in_dense#19699 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19665 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19673 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_bucket#19632_prev#19664, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_in_dense#19699, #G_stored#19724, #G_stored#19737, #active#19665, #bucket#19642, #changed#19673, #delta#19630, #hi#19645, #lo#19644, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_3b9af2db5db74774a3e89ad95f02b850_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_3b9af2db5db74774a3e89ad95f02b850(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_3b9af2db5db74774a3e89ad95f02b850_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##active#19665_in_dense#19699 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_in_alt#19712 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_dense#19716, ##D_reached#19646_new#19672, ##active#19665_alt#19696, ##active#19665_in_alt#19712, #G_stored#19724, #G_stored#19737, #bucket#19642, #delta#19630, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_37a9125f756a4583a2adb8bb81a35d24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_37a9125f756a4583a2adb8bb81a35d24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_37a9125f756a4583a2adb8bb81a35d24_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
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
# arguments: ###D_reached#19646_new#19672_in_dense#19716 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_in_alt#19744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ###D_reached#19646_new#19672_in_alt#19744, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #bucket#19642, #delta#19630, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_4a7d44c6bed146e4a8e7ffa564250f8a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_4a7d44c6bed146e4a8e7ffa564250f8a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_4a7d44c6bed146e4a8e7ffa564250f8a_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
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
# arguments: ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19646_new#19672_nnz_count#19717 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19646_new#19672_alt#19713, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #bucket#19642, #delta#19630, #start#19631, D, G, ###D_reached#19646_new#19672_nnz_count#19717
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
    Finch.@finch_kernel function kernel_cb5f8c6f37b0423fb994f097eed98e4f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_cb5f8c6f37b0423fb994f097eed98e4f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_cb5f8c6f37b0423fb994f097eed98e4f_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 35
# arguments: #bucket#19642 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19646_new#19672_alt#19713 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19646_new#19672 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19665_alt#19696 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#19643 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19649 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19646_new#19672_alt#19713, ##D_reached#19646_new#19672, ##active#19665_alt#19696, #G_stored#19724, #G_stored#19737, #bucket#19642, #condition#19649, #delta#19630, #start#19631, D, G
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
    Finch.@finch_kernel function kernel_da0b1e82f0514578a10650b18550a9b9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_da0b1e82f0514578a10650b18550a9b9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_da0b1e82f0514578a10650b18550a9b9_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13)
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
# arguments: #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19632 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19633 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19634 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_bucket#19632, #G_H#19638, #G_L#19635, #delta#19630, #init_arg#19633, #init_arg#19634, #start#19631, D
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
    Finch.@finch_kernel function kernel_5fcdc2660bc549b7b4e9533c71a7b44d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_5fcdc2660bc549b7b4e9533c71a7b44d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_results = kernel_5fcdc2660bc549b7b4e9533c71a7b44d_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: #D_bucket#19632 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19654 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19651 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19632, #D_reached#19654, #G_H#19638, #G_L#19635, #bucket#19650, #condition#19660, #delta#19630, #start#19631, D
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
    Finch.@finch_kernel function kernel_efb62a8f60794343b57c25b565c2cc4e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

function kernel_efb62a8f60794343b57c25b565c2cc4e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_efb62a8f60794343b57c25b565c2cc4e_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 38
# arguments: #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19681 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19667_in_dense#19748 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19667_nnz_count#19749 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_in_dense#19748, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #changed#19681, #delta#19630, #hi#19653, #lo#19652, #start#19631, D, ##active#19667_nnz_count#19749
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
    Finch.@finch_kernel function kernel_ce1f32d41e66401a9ecd54f62e3de996_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

function kernel_ce1f32d41e66401a9ecd54f62e3de996(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_ce1f32d41e66401a9ecd54f62e3de996_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20)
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
# arguments: ##active#19667_stored#19770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_stored#19771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_size#19772 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_size#19768 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_size#19769 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_est#19774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_use_dense#19767 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_use_dense#19767, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_82a05c5feb2f4afab8a4c42a4712fb01_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v21[] := (v20[] > (0.04 * (v4[] * v5[])))
        return v6,v21,v7,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_82a05c5feb2f4afab8a4c42a4712fb01(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_82a05c5feb2f4afab8a4c42a4712fb01_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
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
# arguments: #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_nnz_count#19766 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19654_new#19680_alt#19762, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D, ###D_reached#19654_new#19680_nnz_count#19766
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
    Finch.@finch_kernel function kernel_7ebdf234b3b24ac6b743b36b3789917c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_7ebdf234b3b24ac6b743b36b3789917c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_7ebdf234b3b24ac6b743b36b3789917c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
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
# arguments: ###D_reached#19654_new#19680_stored#19775 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_stored#19776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_size#19777 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_size#19778 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_use_dense#19767 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19654_new#19680_to_sparse#19779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_to_sparse#19779, ###D_reached#19654_new#19680_use_dense#19767, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_4b07b8450177477d87268ea906dbcb34_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v20,v19,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_4b07b8450177477d87268ea906dbcb34(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_4b07b8450177477d87268ea906dbcb34_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, glam_s_v19, glam_s_v20)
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
# arguments: ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_use_dense#19767 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_use_dense#19767, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_4d03bc5f7a494095a579c05f0da9a286_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_4d03bc5f7a494095a579c05f0da9a286(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_4d03bc5f7a494095a579c05f0da9a286_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
# arguments: #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_use_dense#19767 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_use_dense#19767, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_6f04dffd0f29437489d5c70ee96f2d53_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_6f04dffd0f29437489d5c70ee96f2d53(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_6f04dffd0f29437489d5c70ee96f2d53_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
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
# arguments: ###D_reached#19654_new#19680_use_dense#19767 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_49667aca70da4f7aa1a8ea8f25620bf0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_49667aca70da4f7aa1a8ea8f25620bf0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_49667aca70da4f7aa1a8ea8f25620bf0_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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
# arguments: ###active#19667_alt#19745_size#19783 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19667_alt#19745_stored#19784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_size#19785 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_size#19781 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_size#19782 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_est#19787 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_use_dense#19780 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_use_dense#19780, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_d4eeb24e51b04bfc9365ba587db685e0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v21[] := (v20[] > (0.04 * (v4[] * v5[])))
        return v6,v21,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_d4eeb24e51b04bfc9365ba587db685e0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_d4eeb24e51b04bfc9365ba587db685e0_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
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
# arguments: ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_nnz_count#19766 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19654_new#19680_alt#19762, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D, ###D_reached#19654_new#19680_nnz_count#19766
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
    Finch.@finch_kernel function kernel_de4c8d529ed34b4783b32417a269244a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_de4c8d529ed34b4783b32417a269244a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_de4c8d529ed34b4783b32417a269244a_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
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
# arguments: ###D_reached#19654_new#19680_stored#19788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_stored#19789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_size#19790 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_size#19791 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_use_dense#19780 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19654_new#19680_to_sparse#19792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_to_sparse#19792, ###D_reached#19654_new#19680_use_dense#19780, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
# reuses kernel_4b07b8450177477d87268ea906dbcb34

# block kernel 48
# arguments: ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_use_dense#19780 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_use_dense#19780, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
# reuses kernel_4d03bc5f7a494095a579c05f0da9a286

# block kernel 49
# arguments: ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_use_dense#19780 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_use_dense#19780, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_cd754f2977694503988fc1e0b6e682b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_cd754f2977694503988fc1e0b6e682b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_cd754f2977694503988fc1e0b6e682b8_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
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
# arguments: ###D_reached#19654_new#19680_use_dense#19780 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
# reuses kernel_49667aca70da4f7aa1a8ea8f25620bf0

# block kernel 51
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_df87b5c80355410e86f9215a1cc9333b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_df87b5c80355410e86f9215a1cc9333b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_df87b5c80355410e86f9215a1cc9333b_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: ###D_reached#19654_new#19680_stored#19753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_stored#19754 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_size#19751 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19667_size#19752 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_est#19755 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_4d32d125d99d46adad9e80754ba47e9d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v21,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_4d32d125d99d46adad9e80754ba47e9d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_4d32d125d99d46adad9e80754ba47e9d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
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
# arguments: ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_nnz_count#19749 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D, ##active#19667_nnz_count#19749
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
    Finch.@finch_kernel function kernel_d3afed58bce04b5b802ee3cc35d3e614_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_d3afed58bce04b5b802ee3cc35d3e614(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_d3afed58bce04b5b802ee3cc35d3e614_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##active#19667_stored#19756 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_stored#19757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_size#19758 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19667_size#19759 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19667_to_sparse#19760 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_to_sparse#19760, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_ba97d90dac4f4e19ba955c37779af333_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v7,v8,v9,v10,v21,v20,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

function kernel_ba97d90dac4f4e19ba955c37779af333(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_ba97d90dac4f4e19ba955c37779af333_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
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
# arguments: #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_d62fed58eb554ddf91413ce4dd2e5daa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_d62fed58eb554ddf91413ce4dd2e5daa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_d62fed58eb554ddf91413ce4dd2e5daa_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18)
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
# arguments: ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_ac7962cfb0584769831f2acf3f9b0586_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_ac7962cfb0584769831f2acf3f9b0586(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_ac7962cfb0584769831f2acf3f9b0586_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_4d7a5b4ff0de40c0bfeeddecb0e37502_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_4d7a5b4ff0de40c0bfeeddecb0e37502(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_4d7a5b4ff0de40c0bfeeddecb0e37502_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: ###D_reached#19654_new#19680_stored#19753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_stored#19754 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_size#19751 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19667_size#19752 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_est#19755 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
# reuses kernel_4d32d125d99d46adad9e80754ba47e9d

# block kernel 59
# arguments: ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_nnz_count#19749 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D, ##active#19667_nnz_count#19749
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
    Finch.@finch_kernel function kernel_9cf55b609ab84624bb34dd0b218f8621_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_9cf55b609ab84624bb34dd0b218f8621(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_9cf55b609ab84624bb34dd0b218f8621_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##active#19667_stored#19756 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_stored#19757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_size#19758 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19667_size#19759 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19667_to_sparse#19760 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_to_sparse#19760, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
# reuses kernel_ba97d90dac4f4e19ba955c37779af333

# block kernel 61
# arguments: #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
# reuses kernel_d62fed58eb554ddf91413ce4dd2e5daa

# block kernel 62
# arguments: ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_aef50be2faf04805877b87c09930fd4c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_aef50be2faf04805877b87c09930fd4c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_aef50be2faf04805877b87c09930fd4c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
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
# arguments: ##active#19667_use_dense#19750 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_in_dense#19748 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_in_dense#19748, ##active#19667_use_dense#19750, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_e34ddcc190c14d71ad3858c9a6e18832_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_e34ddcc190c14d71ad3858c9a6e18832(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_e34ddcc190c14d71ad3858c9a6e18832_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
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
# arguments: #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_in_dense#19748 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#19681 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_in_dense#19748, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #changed#19681, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_f19e41f331a042c9ab9a18d0aeb4c024_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_f19e41f331a042c9ab9a18d0aeb4c024(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_f19e41f331a042c9ab9a18d0aeb4c024_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
# arguments: ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19632_prev#19666 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_in_dense#19748 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19667 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#19681 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_bucket#19632_prev#19666, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_in_dense#19748, #G_H#19638, #G_L#19635, #active#19667, #bucket#19650, #changed#19681, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_299b4c853870434987a3b1e09154a57f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_299b4c853870434987a3b1e09154a57f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_299b4c853870434987a3b1e09154a57f_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
# arguments: ##active#19667_in_dense#19748 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19667_in_alt#19761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_dense#19765, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, ##active#19667_in_alt#19761, #G_H#19638, #G_L#19635, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_8dae227911fc4a5a8b807fcbe3f63315_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_8dae227911fc4a5a8b807fcbe3f63315(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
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
    glam_results = kernel_8dae227911fc4a5a8b807fcbe3f63315_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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
# arguments: ###D_reached#19654_new#19680_in_dense#19765 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_in_alt#19793 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ###D_reached#19654_new#19680_in_alt#19793, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D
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
    Finch.@finch_kernel function kernel_05bdfadeb67842e28ac0bdb9ac01820d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_05bdfadeb67842e28ac0bdb9ac01820d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_05bdfadeb67842e28ac0bdb9ac01820d_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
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
# arguments: ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19654_new#19680_nnz_count#19766 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19654_new#19680_alt#19762, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #bucket#19650, #delta#19630, #hi#19653, #lo#19652, #start#19631, D, ###D_reached#19654_new#19680_nnz_count#19766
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
    Finch.@finch_kernel function kernel_260b08086921421aa6cb5f151ba13a2b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_260b08086921421aa6cb5f151ba13a2b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_260b08086921421aa6cb5f151ba13a2b_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19638 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19650 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19631 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19654_new#19680_alt#19762 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19654_new#19680 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19635_stored#19773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19635_stored#19786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19667_alt#19745 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19635 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19632 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#19657 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#19651 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19654_new#19680_alt#19762, ##D_reached#19654_new#19680, ##G_L#19635_stored#19773, ##G_L#19635_stored#19786, ##active#19667_alt#19745, #G_H#19638, #G_L#19635, #bucket#19650, #condition#19660, #delta#19630, #start#19631, D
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
    Finch.@finch_kernel function kernel_a345c3227c424300bde698dd206dd0a8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_a345c3227c424300bde698dd206dd0a8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a345c3227c424300bde698dd206dd0a8_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_nnz_count#19798 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#19670, #active#19671, D, D_new, G, ##active#19671_nnz_count#19798
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_fc6fa397a30c4e99ae60607c993c4613_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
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

function kernel_fc6fa397a30c4e99ae60607c993c4613(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_fc6fa397a30c4e99ae60607c993c4613_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6, v7)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 71
# arguments: #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19689 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#19688, #D_prev#19670, #active#19671, #changed#19689, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_88faba59c98a4d77b10f77ba05c20dc7_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_88faba59c98a4d77b10f77ba05c20dc7(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_88faba59c98a4d77b10f77ba05c20dc7_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 72
# arguments: ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19689 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_in_dense#19797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#19671_alt#19794, ##active#19671_in_dense#19797, #D_new_new#19688, #D_prev#19670, #active#19671, #changed#19689, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ef98ac3abd764bfda816a05da981f516_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_ef98ac3abd764bfda816a05da981f516(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_ef98ac3abd764bfda816a05da981f516_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 73
# arguments: ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_in_dense#19797 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19689 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_in_dense#19797, #D_new_new#19688, #D_prev#19670, #active#19671, #changed#19689, D, G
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
    Finch.@finch_kernel function kernel_c3f879f3c9f84a3ab2bc7be526be876a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_c3f879f3c9f84a3ab2bc7be526be876a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_c3f879f3c9f84a3ab2bc7be526be876a_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 74
# arguments: ##active#19671_stored#19821 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_stored#19822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19823 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_size#19819 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_size#19820 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_est#19825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_use_dense#19818 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_use_dense#19818, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_7f0cdb2d75744f9196122f313c1b1b58_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v3,v10,v11,v12,v13
    end
end)

function kernel_7f0cdb2d75744f9196122f313c1b1b58(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_7f0cdb2d75744f9196122f313c1b1b58_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_nnz_count#19817 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19688_alt#19813, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G, ##D_new_new#19688_nnz_count#19817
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
    Finch.@finch_kernel function kernel_efb2565e51b841629ba682cf17941a86_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_efb2565e51b841629ba682cf17941a86(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_efb2565e51b841629ba682cf17941a86_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 76
# arguments: ##D_new_new#19688_stored#19826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_stored#19827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_size#19828 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_size#19829 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_use_dense#19818 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19688_to_sparse#19830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_to_sparse#19830, ##D_new_new#19688_use_dense#19818, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_9cfb3c0b147e41ce9ed9dac683b282d2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v4,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_9cfb3c0b147e41ce9ed9dac683b282d2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_9cfb3c0b147e41ce9ed9dac683b282d2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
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
# arguments: #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_use_dense#19818 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_use_dense#19818, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_d897893fbd444312bc5260a1ba331146_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_d897893fbd444312bc5260a1ba331146(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_d897893fbd444312bc5260a1ba331146_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 78
# arguments: #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_use_dense#19818 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_use_dense#19818, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_3f53b99839294676bb09700ce429a8f8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_3f53b99839294676bb09700ce429a8f8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_3f53b99839294676bb09700ce429a8f8_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 79
# arguments: ##D_new_new#19688_use_dense#19818 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_7aea8ab9aa53421d9ebaa1d2323fd226_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_7aea8ab9aa53421d9ebaa1d2323fd226(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_7aea8ab9aa53421d9ebaa1d2323fd226_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 80
# arguments: ###active#19671_alt#19794_size#19834 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#19671_alt#19794_stored#19835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#19836 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_size#19832 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_size#19833 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_est#19838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_use_dense#19831 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_use_dense#19831, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_ac3426f226be410bb0fa212c9979d049_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13
    end
end)

function kernel_ac3426f226be410bb0fa212c9979d049(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_ac3426f226be410bb0fa212c9979d049_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_nnz_count#19817 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19688_alt#19813, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G, ##D_new_new#19688_nnz_count#19817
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
    Finch.@finch_kernel function kernel_5241f986eddc42bcac0d4a16261a912f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_5241f986eddc42bcac0d4a16261a912f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_5241f986eddc42bcac0d4a16261a912f_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 82
# arguments: ##D_new_new#19688_stored#19839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_stored#19840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_size#19841 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_size#19842 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_use_dense#19831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19688_to_sparse#19843 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_to_sparse#19843, ##D_new_new#19688_use_dense#19831, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
# reuses kernel_9cfb3c0b147e41ce9ed9dac683b282d2

# block kernel 83
# arguments: #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_use_dense#19831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_use_dense#19831, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
# reuses kernel_d897893fbd444312bc5260a1ba331146

# block kernel 84
# arguments: ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_use_dense#19831 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_use_dense#19831, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_88dc914597994b0bb03413237b01151b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_88dc914597994b0bb03413237b01151b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_88dc914597994b0bb03413237b01151b_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 85
# arguments: ##D_new_new#19688_use_dense#19831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
# reuses kernel_7aea8ab9aa53421d9ebaa1d2323fd226

# block kernel 86
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_425e92b85ef8479d9902445898d3b394_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_425e92b85ef8479d9902445898d3b394(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_425e92b85ef8479d9902445898d3b394_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 87
# arguments: #D_stored#19802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_stored#19804 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_stored#19805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_size#19800 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19671_size#19801 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_est#19806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_dcb58bdb15f84fa69f6d4b6a1b863562_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min((v0[] * v1[]),(v2[] * v3[])),(v4[] * v5[]))
        v17[] := (v16[] > (0.04 * (v4[] * v5[])))
        return v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_dcb58bdb15f84fa69f6d4b6a1b863562(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_dcb58bdb15f84fa69f6d4b6a1b863562_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_nnz_count#19798 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G, ##active#19671_nnz_count#19798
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
    Finch.@finch_kernel function kernel_de8517d45fc4462686eb5de4c7a37e8e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_de8517d45fc4462686eb5de4c7a37e8e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_de8517d45fc4462686eb5de4c7a37e8e_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 89
# arguments: ##active#19671_stored#19807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_stored#19808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_size#19809 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19671_size#19810 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_to_sparse#19811 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_to_sparse#19811, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_a42d443f2fb14da2b82aa4bf377e36e8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_a42d443f2fb14da2b82aa4bf377e36e8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_a42d443f2fb14da2b82aa4bf377e36e8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15)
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
# arguments: #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_692acdb9f1fc43e7b4de60f650b9a2a7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_692acdb9f1fc43e7b4de60f650b9a2a7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_692acdb9f1fc43e7b4de60f650b9a2a7_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 91
# arguments: #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_a802237e6897428c9b94325dc08c0184_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_a802237e6897428c9b94325dc08c0184(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_a802237e6897428c9b94325dc08c0184_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_0bbde16193034c2bbacc61570435e957_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_0bbde16193034c2bbacc61570435e957(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_0bbde16193034c2bbacc61570435e957_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: #D_stored#19802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_stored#19804 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19688_stored#19805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_size#19800 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19671_size#19801 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_est#19806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
# reuses kernel_dcb58bdb15f84fa69f6d4b6a1b863562

# block kernel 94
# arguments: ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_nnz_count#19798 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G, ##active#19671_nnz_count#19798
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
    Finch.@finch_kernel function kernel_7253bdddb54048ceb1f836d7d176c15b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_7253bdddb54048ceb1f836d7d176c15b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_7253bdddb54048ceb1f836d7d176c15b_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 95
# arguments: ##active#19671_stored#19807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_stored#19808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19671_size#19809 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19671_size#19810 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_to_sparse#19811 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_to_sparse#19811, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
# reuses kernel_a42d443f2fb14da2b82aa4bf377e36e8

# block kernel 96
# arguments: #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
# reuses kernel_692acdb9f1fc43e7b4de60f650b9a2a7

# block kernel 97
# arguments: ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_1b00fc04b0f043c3993ed6ab9b7a1ba5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_1b00fc04b0f043c3993ed6ab9b7a1ba5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_1b00fc04b0f043c3993ed6ab9b7a1ba5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 98
# arguments: ##active#19671_use_dense#19799 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_in_dense#19797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_in_dense#19797, ##active#19671_use_dense#19799, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, D, G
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
    Finch.@finch_kernel function kernel_3b205be9dd364bb5bd2bd336bff0a1a0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3b205be9dd364bb5bd2bd336bff0a1a0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3b205be9dd364bb5bd2bd336bff0a1a0_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_in_dense#19797 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19689 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_in_dense#19797, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, #changed#19689, D, G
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
    Finch.@finch_kernel function kernel_8d08c694c0104c5dbcd814814ddf9b8e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_8d08c694c0104c5dbcd814814ddf9b8e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_8d08c694c0104c5dbcd814814ddf9b8e_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 100
# arguments: ##active#19671_alt#19794 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19670 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_alt#19813 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19671_in_dense#19797 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19688 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19671 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19689 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_alt#19813, ##D_new_new#19688_in_dense#19816, ##active#19671_alt#19794, ##active#19671_in_dense#19797, #D_new_new#19688, #D_prev#19670, #G_stored#19824, #G_stored#19837, #active#19671, #changed#19689, D, G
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
    Finch.@finch_kernel function kernel_c23779d152ab44d0bcdd8b5096ca5642_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_c23779d152ab44d0bcdd8b5096ca5642(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_c23779d152ab44d0bcdd8b5096ca5642_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 101
# arguments: ##active#19671_in_dense#19797 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19671_in_alt#19812 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_in_dense#19816, ##active#19671_in_alt#19812, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_affd606e2e804a06acfc52352f95c882_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_affd606e2e804a06acfc52352f95c882(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_affd606e2e804a06acfc52352f95c882_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 102
# arguments: ##D_new_new#19688_in_dense#19816 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19688_in_alt#19844 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19688_in_alt#19844, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_cca7cb8c31af4bcf8ebc29339ab8da51_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_cca7cb8c31af4bcf8ebc29339ab8da51(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_cca7cb8c31af4bcf8ebc29339ab8da51_scalars(glam_s_v0, v1, glam_s_v2)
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
    local nS0, nG0, D_new, D, _ok_19662, _condition_19663, _delta_19630, _start_19631, _init_arg_19633, _init_arg_19634, _D_bucket_19632, _ok_19641, _condition_19661, _D_reached_19646, _bucket_19642, _remaining_19643, _condition_19649, _init_arg_19674, _init_arg_19675, _active_19665, __active_19665_nnz_count_19700, _init_arg_19678, _init_arg_19679, __D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, _init_arg_19697, _init_arg_19698, __active_19665_alt_19696, _init_arg_19714, _init_arg_19715, ___D_reached_19646_new_19672_alt_19713, _G_stored_19724, _G_stored_19737, _lo_19644, _hi_19645, __D_bucket_19632_prev_19664, _changed_19673, __active_19665_in_dense_19699, ___D_reached_19646_new_19672_in_dense_19716, ___D_reached_19646_new_19672_size_19719, ___D_reached_19646_new_19672_size_19720, __active_19665_stored_19721, __active_19665_stored_19722, _G_size_19723, ___D_reached_19646_new_19672_est_19725, ___D_reached_19646_new_19672_use_dense_19718, ___D_reached_19646_new_19672_stored_19726, ___D_reached_19646_new_19672_stored_19727, ___D_reached_19646_new_19672_size_19728, ___D_reached_19646_new_19672_size_19729, ___D_reached_19646_new_19672_to_sparse_19730, ___D_reached_19646_new_19672_size_19732, ___D_reached_19646_new_19672_size_19733, ___active_19665_alt_19696_size_19734, ___active_19665_alt_19696_stored_19735, _G_size_19736, ___D_reached_19646_new_19672_est_19738, ___D_reached_19646_new_19672_use_dense_19731, ___D_reached_19646_new_19672_stored_19739, ___D_reached_19646_new_19672_stored_19740, ___D_reached_19646_new_19672_size_19741, ___D_reached_19646_new_19672_size_19742, ___D_reached_19646_new_19672_to_sparse_19743, __active_19665_size_19702, __active_19665_size_19703, ___D_reached_19646_new_19672_stored_19704, ___D_reached_19646_new_19672_stored_19705, __active_19665_est_19706, __active_19665_use_dense_19701, __active_19665_stored_19707, __active_19665_stored_19708, __active_19665_size_19709, __active_19665_size_19710, __active_19665_to_sparse_19711, __active_19665_in_alt_19712, ___D_reached_19646_new_19672_in_alt_19744, _G_L_19635, _G_H_19638, _D_reached_19654, _bucket_19650, _remaining_19651, _condition_19660, _init_arg_19682, _init_arg_19683, _active_19667, __active_19667_nnz_count_19749, _init_arg_19686, _init_arg_19687, __D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, _init_arg_19746, _init_arg_19747, __active_19667_alt_19745, _init_arg_19763, _init_arg_19764, ___D_reached_19654_new_19680_alt_19762, __G_L_19635_stored_19773, __G_L_19635_stored_19786, _lo_19652, _hi_19653, __D_bucket_19632_prev_19666, _changed_19681, __active_19667_in_dense_19748, ___D_reached_19654_new_19680_in_dense_19765, ___D_reached_19654_new_19680_size_19768, ___D_reached_19654_new_19680_size_19769, __active_19667_stored_19770, __active_19667_stored_19771, __G_L_19635_size_19772, ___D_reached_19654_new_19680_est_19774, ___D_reached_19654_new_19680_use_dense_19767, ___D_reached_19654_new_19680_stored_19775, ___D_reached_19654_new_19680_stored_19776, ___D_reached_19654_new_19680_size_19777, ___D_reached_19654_new_19680_size_19778, ___D_reached_19654_new_19680_to_sparse_19779, ___D_reached_19654_new_19680_size_19781, ___D_reached_19654_new_19680_size_19782, ___active_19667_alt_19745_size_19783, ___active_19667_alt_19745_stored_19784, __G_L_19635_size_19785, ___D_reached_19654_new_19680_est_19787, ___D_reached_19654_new_19680_use_dense_19780, ___D_reached_19654_new_19680_stored_19788, ___D_reached_19654_new_19680_stored_19789, ___D_reached_19654_new_19680_size_19790, ___D_reached_19654_new_19680_size_19791, ___D_reached_19654_new_19680_to_sparse_19792, __active_19667_size_19751, __active_19667_size_19752, ___D_reached_19654_new_19680_stored_19753, ___D_reached_19654_new_19680_stored_19754, __active_19667_est_19755, __active_19667_use_dense_19750, __active_19667_stored_19756, __active_19667_stored_19757, __active_19667_size_19758, __active_19667_size_19759, __active_19667_to_sparse_19760, __active_19667_in_alt_19761, ___D_reached_19654_new_19680_in_alt_19793, _D_reached_heavy_19657, _active_19671, _D_prev_19670, __active_19671_nnz_count_19798, _init_arg_19694, _init_arg_19695, _D_new_new_19688, __D_new_new_19688_nnz_count_19817, _changed_19689, _init_arg_19795, _init_arg_19796, __active_19671_alt_19794, __active_19671_in_dense_19797, _init_arg_19814, _init_arg_19815, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, _G_stored_19824, _G_stored_19837, __D_new_new_19688_size_19819, __D_new_new_19688_size_19820, __active_19671_stored_19821, __active_19671_stored_19822, _G_size_19823, __D_new_new_19688_est_19825, __D_new_new_19688_use_dense_19818, __D_new_new_19688_stored_19826, __D_new_new_19688_stored_19827, __D_new_new_19688_size_19828, __D_new_new_19688_size_19829, __D_new_new_19688_to_sparse_19830, __D_new_new_19688_size_19832, __D_new_new_19688_size_19833, ___active_19671_alt_19794_size_19834, ___active_19671_alt_19794_stored_19835, _G_size_19836, __D_new_new_19688_est_19838, __D_new_new_19688_use_dense_19831, __D_new_new_19688_stored_19839, __D_new_new_19688_stored_19840, __D_new_new_19688_size_19841, __D_new_new_19688_size_19842, __D_new_new_19688_to_sparse_19843, __active_19671_size_19800, __active_19671_size_19801, _D_stored_19802, _D_stored_19803, __D_new_new_19688_stored_19804, __D_new_new_19688_stored_19805, __active_19671_est_19806, __active_19671_use_dense_19799, __active_19671_stored_19807, __active_19671_stored_19808, __active_19671_size_19809, __active_19671_size_19810, __active_19671_to_sparse_19811, __active_19671_in_alt_19812, __D_new_new_19688_in_alt_19844
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_19662 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_19663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_19663, D, D_new, G, ) = kernel_34572e033aa9470ca86224726b90dfe6(S, G, D_new, D, _ok_19662, _condition_19663, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_19662 = glam_release!(_ok_19662, glam_args)
    if _condition_19663[]
        _condition_19663 = glam_release!(_condition_19663, glam_args)
        _delta_19630 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_19631 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_delta_19630, _start_19631, D, G, ) = kernel_5dea984b859440438cae611bd65b41cc(D, G, _delta_19630, _start_19631, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _init_arg_19633 = glam_size(D, 0)
        _init_arg_19634 = glam_size(D, 1)
        _D_bucket_19632 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19633[]) * Int(_init_arg_19634[]))), Int(_init_arg_19634[])), Int(_init_arg_19633[])))
        _ok_19641 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_19661 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_19632, _condition_19661, _delta_19630, _init_arg_19633, _init_arg_19634, _start_19631, D, G, ) = kernel_443c8b1c4aa242e39d94cc9dbac20a4d(G, _delta_19630, _D_bucket_19632, _init_arg_19633, _init_arg_19634, _start_19631, D, _ok_19641, _condition_19661, finch_size(G, 0), finch_size(G, 1))
        _ok_19641 = glam_release!(_ok_19641, glam_args)
        if _condition_19661[]
            _condition_19661 = glam_release!(_condition_19661, glam_args)
            _D_reached_19646 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19633[]) * Int(_init_arg_19634[]))), Int(_init_arg_19634[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19633[]) + 1)), zeros(Bool, Int(_init_arg_19633[]) * Int(_init_arg_19634[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19633[])))
            _init_arg_19633 = glam_release!(_init_arg_19633, glam_args)
            _init_arg_19634 = glam_release!(_init_arg_19634, glam_args)
            _bucket_19642 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19643 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_19632, _D_reached_19646, _bucket_19642, _condition_19649, _delta_19630, _start_19631, D, G, ) = kernel_6d42222979714a629630abf0f833773b(_D_bucket_19632, _D_reached_19646, _delta_19630, _start_19631, D, G, _bucket_19642, _remaining_19643, _condition_19649)
            _remaining_19643 = glam_release!(_remaining_19643, glam_args)
            _init_arg_19674 = glam_size(_D_bucket_19632, 0)
            _init_arg_19675 = glam_size(_D_bucket_19632, 1)
            _D_bucket_19632 = glam_release!(_D_bucket_19632, glam_args)
            _active_19665 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19674[]) * Int(_init_arg_19675[]))), Int(_init_arg_19675[])), Int(_init_arg_19674[])))
            _init_arg_19674 = glam_release!(_init_arg_19674, glam_args)
            _init_arg_19675 = glam_release!(_init_arg_19675, glam_args)
            __active_19665_nnz_count_19700 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19665_nnz_count_19700 = glam_release!(__active_19665_nnz_count_19700, glam_args)
            _init_arg_19678 = glam_size(_D_reached_19646, 0)
            _init_arg_19679 = glam_size(_D_reached_19646, 1)
            _D_reached_19646 = glam_release!(_D_reached_19646, glam_args)
            __D_reached_19646_new_19672 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19678[]) * Int(_init_arg_19679[]))), Int(_init_arg_19679[])), Int(_init_arg_19678[])))
            _init_arg_19678 = glam_release!(_init_arg_19678, glam_args)
            _init_arg_19679 = glam_release!(_init_arg_19679, glam_args)
            ___D_reached_19646_new_19672_nnz_count_19717 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19697 = glam_size(_active_19665, 0)
            _init_arg_19698 = glam_size(_active_19665, 1)
            _active_19665 = glam_release!(_active_19665, glam_args)
            __active_19665_alt_19696 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19697[]) * Int(_init_arg_19698[]))), Int(_init_arg_19698[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19697[]) + 1)), zeros(Bool, Int(_init_arg_19697[]) * Int(_init_arg_19698[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19697[])))
            _init_arg_19697 = glam_release!(_init_arg_19697, glam_args)
            _init_arg_19698 = glam_release!(_init_arg_19698, glam_args)
            _init_arg_19714 = glam_size(__D_reached_19646_new_19672, 0)
            _init_arg_19715 = glam_size(__D_reached_19646_new_19672, 1)
            ___D_reached_19646_new_19672_alt_19713 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19714[]) * Int(_init_arg_19715[]))), Int(_init_arg_19715[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19714[]) + 1)), zeros(Bool, Int(_init_arg_19714[]) * Int(_init_arg_19715[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19714[])))
            _init_arg_19714 = glam_release!(_init_arg_19714, glam_args)
            _init_arg_19715 = glam_release!(_init_arg_19715, glam_args)
            _G_stored_19724 = glam_dimension_size(G, 1)
            _G_stored_19737 = glam_dimension_size(G, 1)
            while _condition_19649[]
                _condition_19649 = glam_release!(_condition_19649, glam_args)
                _lo_19644 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19645 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_19665 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_19632_prev_19664 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_19673 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19665_in_dense_19699 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_19646_new_19672_in_dense_19716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19665_nnz_count_19700 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_in_dense_19699, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _changed_19673, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_nnz_count_19700, ) = kernel_f76e6aaaa63d47368316dc9c1ff88b5c(_start_19631, _bucket_19642, _delta_19630, D, ___D_reached_19646_new_19672_alt_19713, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, G, _lo_19644, _hi_19645, _active_19665, __D_bucket_19632_prev_19664, _changed_19673, __active_19665_in_dense_19699, ___D_reached_19646_new_19672_in_dense_19716, __active_19665_nnz_count_19700, finch_size(D, 0), finch_size(D, 1))
                while _changed_19673[]
                    _changed_19673 = glam_release!(_changed_19673, glam_args)
                    ___D_reached_19646_new_19672_in_dense_19716 = glam_release!(___D_reached_19646_new_19672_in_dense_19716, glam_args)
                    if __active_19665_in_dense_19699[]
                        __active_19665_in_dense_19699 = glam_release!(__active_19665_in_dense_19699, glam_args)
                        ___D_reached_19646_new_19672_size_19719 = glam_size(__D_reached_19646_new_19672, 0)
                        ___D_reached_19646_new_19672_size_19720 = glam_size(__D_reached_19646_new_19672, 1)
                        __active_19665_stored_19721 = glam_nnz(_active_19665, __active_19665_nnz_count_19700, 0)
                        __active_19665_stored_19722 = glam_nnz(_active_19665, __active_19665_nnz_count_19700, 1)
                        _G_size_19723 = glam_size(G, 0)
                        ___D_reached_19646_new_19672_est_19725 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19646_new_19672_use_dense_19718 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_use_dense_19718, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_a24f40e8642042f39f20115bf3733bae(__active_19665_stored_19721, __active_19665_stored_19722, _G_size_19723, _G_stored_19724, ___D_reached_19646_new_19672_size_19719, ___D_reached_19646_new_19672_size_19720, ___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_est_19725, ___D_reached_19646_new_19672_use_dense_19718)
                        ___D_reached_19646_new_19672_est_19725 = glam_release!(___D_reached_19646_new_19672_est_19725, glam_args)
                        ___D_reached_19646_new_19672_size_19719 = glam_release!(___D_reached_19646_new_19672_size_19719, glam_args)
                        ___D_reached_19646_new_19672_size_19720 = glam_release!(___D_reached_19646_new_19672_size_19720, glam_args)
                        __active_19665_stored_19721 = glam_release!(__active_19665_stored_19721, glam_args)
                        __active_19665_stored_19722 = glam_release!(__active_19665_stored_19722, glam_args)
                        _G_size_19723 = glam_release!(_G_size_19723, glam_args)
                        if ___D_reached_19646_new_19672_use_dense_19718[]
                            ___D_reached_19646_new_19672_nnz_count_19717 = glam_release!(___D_reached_19646_new_19672_nnz_count_19717, glam_args)
                            __D_reached_19646_new_19672 = glam_release!(__D_reached_19646_new_19672, glam_args)
                            __D_reached_19646_new_19672 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19665, 0), finch_size(G, 1), ))
                            ___D_reached_19646_new_19672_nnz_count_19717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_nnz_count_19717, ) = kernel_7f40a531d7924a40b1ba9cfadae028f7(_active_19665, G, ___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, __D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, finch_size(_active_19665, 0), finch_size(_active_19665, 1), finch_size(G, 1))
                            ___D_reached_19646_new_19672_use_dense_19718 = glam_release!(___D_reached_19646_new_19672_use_dense_19718, glam_args)
                            ___D_reached_19646_new_19672_stored_19726 = glam_nnz(__D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, 0)
                            ___D_reached_19646_new_19672_stored_19727 = glam_nnz(__D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, 1)
                            ___D_reached_19646_new_19672_size_19728 = glam_size(__D_reached_19646_new_19672, 0)
                            ___D_reached_19646_new_19672_size_19729 = glam_size(__D_reached_19646_new_19672, 1)
                            ___D_reached_19646_new_19672_use_dense_19718 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19646_new_19672_to_sparse_19730 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_to_sparse_19730, ___D_reached_19646_new_19672_use_dense_19718, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_692f2f4dfb5d4aaba95f4ccab52572a5(___D_reached_19646_new_19672_stored_19726, ___D_reached_19646_new_19672_stored_19727, ___D_reached_19646_new_19672_size_19728, ___D_reached_19646_new_19672_size_19729, ___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_use_dense_19718, ___D_reached_19646_new_19672_to_sparse_19730)
                            ___D_reached_19646_new_19672_size_19728 = glam_release!(___D_reached_19646_new_19672_size_19728, glam_args)
                            ___D_reached_19646_new_19672_size_19729 = glam_release!(___D_reached_19646_new_19672_size_19729, glam_args)
                            ___D_reached_19646_new_19672_stored_19726 = glam_release!(___D_reached_19646_new_19672_stored_19726, glam_args)
                            ___D_reached_19646_new_19672_stored_19727 = glam_release!(___D_reached_19646_new_19672_stored_19727, glam_args)
                            if ___D_reached_19646_new_19672_to_sparse_19730[]
                                ___D_reached_19646_new_19672_to_sparse_19730 = glam_release!(___D_reached_19646_new_19672_to_sparse_19730, glam_args)
                                ___D_reached_19646_new_19672_alt_19713 = glam_release!(___D_reached_19646_new_19672_alt_19713, glam_args)
                                ___D_reached_19646_new_19672_alt_19713 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19646_new_19672, 0), finch_size(__D_reached_19646_new_19672, 1), ))
                                (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_use_dense_19718, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_e91f1b9510a5482990981b008bd3180d(__D_reached_19646_new_19672, ___D_reached_19646_new_19672_use_dense_19718, __D_bucket_19632_prev_19664, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_alt_19713, finch_size(__D_reached_19646_new_19672, 0), finch_size(__D_reached_19646_new_19672, 1))
                            else
                                ___D_reached_19646_new_19672_to_sparse_19730 = glam_release!(___D_reached_19646_new_19672_to_sparse_19730, glam_args)
                            end
                        else
                            ___D_reached_19646_new_19672_alt_19713 = glam_release!(___D_reached_19646_new_19672_alt_19713, glam_args)
                            ___D_reached_19646_new_19672_alt_19713 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19665, 0), finch_size(G, 1), ))
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_use_dense_19718, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_a38461041844483daa7427aa617159a1(_active_19665, G, ___D_reached_19646_new_19672_use_dense_19718, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, ___D_reached_19646_new_19672_alt_19713, finch_size(_active_19665, 0), finch_size(_active_19665, 1), finch_size(G, 1))
                        end
                        ___D_reached_19646_new_19672_in_dense_19716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_220b56ac83d44d50980dac99c692173a(___D_reached_19646_new_19672_use_dense_19718, ___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_in_dense_19716)
                        ___D_reached_19646_new_19672_use_dense_19718 = glam_release!(___D_reached_19646_new_19672_use_dense_19718, glam_args)
                    else
                        __active_19665_in_dense_19699 = glam_release!(__active_19665_in_dense_19699, glam_args)
                        ___D_reached_19646_new_19672_size_19732 = glam_size(__D_reached_19646_new_19672, 0)
                        ___D_reached_19646_new_19672_size_19733 = glam_size(__D_reached_19646_new_19672, 1)
                        ___active_19665_alt_19696_size_19734 = glam_size(__active_19665_alt_19696, 0)
                        ___active_19665_alt_19696_stored_19735 = glam_dimension_size(__active_19665_alt_19696, 1)
                        _G_size_19736 = glam_size(G, 0)
                        ___D_reached_19646_new_19672_est_19738 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19646_new_19672_use_dense_19731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_use_dense_19731, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_078cc937a1734bc7b02d59fb12e93cc5(___active_19665_alt_19696_size_19734, ___active_19665_alt_19696_stored_19735, _G_size_19736, _G_stored_19737, ___D_reached_19646_new_19672_size_19732, ___D_reached_19646_new_19672_size_19733, ___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_est_19738, ___D_reached_19646_new_19672_use_dense_19731)
                        ___D_reached_19646_new_19672_est_19738 = glam_release!(___D_reached_19646_new_19672_est_19738, glam_args)
                        ___D_reached_19646_new_19672_size_19732 = glam_release!(___D_reached_19646_new_19672_size_19732, glam_args)
                        ___D_reached_19646_new_19672_size_19733 = glam_release!(___D_reached_19646_new_19672_size_19733, glam_args)
                        ___active_19665_alt_19696_size_19734 = glam_release!(___active_19665_alt_19696_size_19734, glam_args)
                        ___active_19665_alt_19696_stored_19735 = glam_release!(___active_19665_alt_19696_stored_19735, glam_args)
                        _G_size_19736 = glam_release!(_G_size_19736, glam_args)
                        if ___D_reached_19646_new_19672_use_dense_19731[]
                            ___D_reached_19646_new_19672_nnz_count_19717 = glam_release!(___D_reached_19646_new_19672_nnz_count_19717, glam_args)
                            __D_reached_19646_new_19672 = glam_release!(__D_reached_19646_new_19672, glam_args)
                            __D_reached_19646_new_19672 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19665_alt_19696, 0), finch_size(G, 1), ))
                            ___D_reached_19646_new_19672_nnz_count_19717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_nnz_count_19717, ) = kernel_ae8333b8e8ef4ad3a97e14b646a0faef(__active_19665_alt_19696, G, ___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, __D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, finch_size(__active_19665_alt_19696, 0), finch_size(__active_19665_alt_19696, 1), finch_size(G, 1))
                            ___D_reached_19646_new_19672_use_dense_19731 = glam_release!(___D_reached_19646_new_19672_use_dense_19731, glam_args)
                            ___D_reached_19646_new_19672_stored_19739 = glam_nnz(__D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, 0)
                            ___D_reached_19646_new_19672_stored_19740 = glam_nnz(__D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, 1)
                            ___D_reached_19646_new_19672_size_19741 = glam_size(__D_reached_19646_new_19672, 0)
                            ___D_reached_19646_new_19672_size_19742 = glam_size(__D_reached_19646_new_19672, 1)
                            ___D_reached_19646_new_19672_use_dense_19731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19646_new_19672_to_sparse_19743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_to_sparse_19743, ___D_reached_19646_new_19672_use_dense_19731, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_692f2f4dfb5d4aaba95f4ccab52572a5(___D_reached_19646_new_19672_stored_19739, ___D_reached_19646_new_19672_stored_19740, ___D_reached_19646_new_19672_size_19741, ___D_reached_19646_new_19672_size_19742, ___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_use_dense_19731, ___D_reached_19646_new_19672_to_sparse_19743)
                            ___D_reached_19646_new_19672_size_19741 = glam_release!(___D_reached_19646_new_19672_size_19741, glam_args)
                            ___D_reached_19646_new_19672_size_19742 = glam_release!(___D_reached_19646_new_19672_size_19742, glam_args)
                            ___D_reached_19646_new_19672_stored_19739 = glam_release!(___D_reached_19646_new_19672_stored_19739, glam_args)
                            ___D_reached_19646_new_19672_stored_19740 = glam_release!(___D_reached_19646_new_19672_stored_19740, glam_args)
                            if ___D_reached_19646_new_19672_to_sparse_19743[]
                                ___D_reached_19646_new_19672_to_sparse_19743 = glam_release!(___D_reached_19646_new_19672_to_sparse_19743, glam_args)
                                ___D_reached_19646_new_19672_alt_19713 = glam_release!(___D_reached_19646_new_19672_alt_19713, glam_args)
                                ___D_reached_19646_new_19672_alt_19713 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19646_new_19672, 0), finch_size(__D_reached_19646_new_19672, 1), ))
                                (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_use_dense_19731, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_e91f1b9510a5482990981b008bd3180d(__D_reached_19646_new_19672, ___D_reached_19646_new_19672_use_dense_19731, __D_bucket_19632_prev_19664, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_alt_19713, finch_size(__D_reached_19646_new_19672, 0), finch_size(__D_reached_19646_new_19672, 1))
                            else
                                ___D_reached_19646_new_19672_to_sparse_19743 = glam_release!(___D_reached_19646_new_19672_to_sparse_19743, glam_args)
                            end
                        else
                            ___D_reached_19646_new_19672_alt_19713 = glam_release!(___D_reached_19646_new_19672_alt_19713, glam_args)
                            ___D_reached_19646_new_19672_alt_19713 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19665_alt_19696, 0), finch_size(G, 1), ))
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_use_dense_19731, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_093e167246114dd2b6cf2b3e0e6c49c7(__active_19665_alt_19696, G, ___D_reached_19646_new_19672_use_dense_19731, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, ___D_reached_19646_new_19672_alt_19713, finch_size(__active_19665_alt_19696, 0), finch_size(__active_19665_alt_19696, 1), finch_size(G, 1))
                        end
                        ___D_reached_19646_new_19672_in_dense_19716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_220b56ac83d44d50980dac99c692173a(___D_reached_19646_new_19672_use_dense_19731, ___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ___D_reached_19646_new_19672_in_dense_19716)
                        ___D_reached_19646_new_19672_use_dense_19731 = glam_release!(___D_reached_19646_new_19672_use_dense_19731, glam_args)
                    end
                    if ___D_reached_19646_new_19672_in_dense_19716[]
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_6b8ecb33bfbd4cf58278b37a21ba4ba0(D, __D_reached_19646_new_19672, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, G, finch_size(D, 0), finch_size(D, 1))
                        __active_19665_size_19702 = glam_size(_active_19665, 0)
                        __active_19665_size_19703 = glam_size(_active_19665, 1)
                        ___D_reached_19646_new_19672_stored_19704 = glam_nnz(__D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, 0)
                        ___D_reached_19646_new_19672_stored_19705 = glam_nnz(__D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, 1)
                        __active_19665_est_19706 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19665_use_dense_19701 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_8fe6b85c7b3d4897b7221bf5764917ce(___D_reached_19646_new_19672_stored_19704, ___D_reached_19646_new_19672_stored_19705, __active_19665_size_19702, __active_19665_size_19703, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_est_19706, __active_19665_use_dense_19701)
                        ___D_reached_19646_new_19672_stored_19704 = glam_release!(___D_reached_19646_new_19672_stored_19704, glam_args)
                        ___D_reached_19646_new_19672_stored_19705 = glam_release!(___D_reached_19646_new_19672_stored_19705, glam_args)
                        __active_19665_est_19706 = glam_release!(__active_19665_est_19706, glam_args)
                        __active_19665_size_19702 = glam_release!(__active_19665_size_19702, glam_args)
                        __active_19665_size_19703 = glam_release!(__active_19665_size_19703, glam_args)
                        if __active_19665_use_dense_19701[]
                            __active_19665_nnz_count_19700 = glam_release!(__active_19665_nnz_count_19700, glam_args)
                            _active_19665 = glam_release!(_active_19665, glam_args)
                            _active_19665 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_19646_new_19672, 0), finch_size(__D_reached_19646_new_19672, 1), ))
                            __active_19665_nnz_count_19700 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_nnz_count_19700, ) = kernel_95ea3d60b08c42d59d2afd0f8bce4f0d(__D_reached_19646_new_19672, __D_bucket_19632_prev_19664, D, _lo_19644, _hi_19645, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, G, _active_19665, __active_19665_nnz_count_19700, finch_size(__D_reached_19646_new_19672, 0), finch_size(__D_reached_19646_new_19672, 1))
                            __active_19665_use_dense_19701 = glam_release!(__active_19665_use_dense_19701, glam_args)
                            __active_19665_stored_19707 = glam_nnz(_active_19665, __active_19665_nnz_count_19700, 0)
                            __active_19665_stored_19708 = glam_nnz(_active_19665, __active_19665_nnz_count_19700, 1)
                            __active_19665_size_19709 = glam_size(_active_19665, 0)
                            __active_19665_size_19710 = glam_size(_active_19665, 1)
                            __active_19665_use_dense_19701 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19665_to_sparse_19711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_to_sparse_19711, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_f16a0351c0b848afac1f4e5f4c5b899b(__active_19665_stored_19707, __active_19665_stored_19708, __active_19665_size_19709, __active_19665_size_19710, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_use_dense_19701, __active_19665_to_sparse_19711)
                            __active_19665_size_19709 = glam_release!(__active_19665_size_19709, glam_args)
                            __active_19665_size_19710 = glam_release!(__active_19665_size_19710, glam_args)
                            __active_19665_stored_19707 = glam_release!(__active_19665_stored_19707, glam_args)
                            __active_19665_stored_19708 = glam_release!(__active_19665_stored_19708, glam_args)
                            if __active_19665_to_sparse_19711[]
                                __active_19665_to_sparse_19711 = glam_release!(__active_19665_to_sparse_19711, glam_args)
                                __active_19665_alt_19696 = glam_release!(__active_19665_alt_19696, glam_args)
                                __active_19665_alt_19696 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19665, 0), finch_size(_active_19665, 1), ))
                                (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_ed87271642714c228766329427aa9d8c(_active_19665, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_alt_19696, finch_size(_active_19665, 0), finch_size(_active_19665, 1))
                            else
                                __active_19665_to_sparse_19711 = glam_release!(__active_19665_to_sparse_19711, glam_args)
                            end
                        else
                            __active_19665_alt_19696 = glam_release!(__active_19665_alt_19696, glam_args)
                            __active_19665_alt_19696 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19646_new_19672, 0), finch_size(__D_reached_19646_new_19672, 1), ))
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_34e8674933a7449182ebb1011792a9ef(__D_reached_19646_new_19672, __D_bucket_19632_prev_19664, D, _lo_19644, _hi_19645, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _start_19631, G, __active_19665_alt_19696, finch_size(__D_reached_19646_new_19672, 0), finch_size(__D_reached_19646_new_19672, 1))
                        end
                    else
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_bdfd0351c60343359cc92c59c1494987(D, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, G, finch_size(D, 0), finch_size(D, 1))
                        __active_19665_size_19702 = glam_size(_active_19665, 0)
                        __active_19665_size_19703 = glam_size(_active_19665, 1)
                        ___D_reached_19646_new_19672_stored_19704 = glam_dimension_size(___D_reached_19646_new_19672_alt_19713, 0)
                        ___D_reached_19646_new_19672_stored_19705 = glam_dimension_size(___D_reached_19646_new_19672_alt_19713, 1)
                        __active_19665_est_19706 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19665_use_dense_19701 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_8fe6b85c7b3d4897b7221bf5764917ce(___D_reached_19646_new_19672_stored_19704, ___D_reached_19646_new_19672_stored_19705, __active_19665_size_19702, __active_19665_size_19703, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_est_19706, __active_19665_use_dense_19701)
                        ___D_reached_19646_new_19672_stored_19704 = glam_release!(___D_reached_19646_new_19672_stored_19704, glam_args)
                        ___D_reached_19646_new_19672_stored_19705 = glam_release!(___D_reached_19646_new_19672_stored_19705, glam_args)
                        __active_19665_est_19706 = glam_release!(__active_19665_est_19706, glam_args)
                        __active_19665_size_19702 = glam_release!(__active_19665_size_19702, glam_args)
                        __active_19665_size_19703 = glam_release!(__active_19665_size_19703, glam_args)
                        if __active_19665_use_dense_19701[]
                            __active_19665_nnz_count_19700 = glam_release!(__active_19665_nnz_count_19700, glam_args)
                            _active_19665 = glam_release!(_active_19665, glam_args)
                            _active_19665 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19646_new_19672_alt_19713, 0), finch_size(___D_reached_19646_new_19672_alt_19713, 1), ))
                            __active_19665_nnz_count_19700 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_nnz_count_19700, ) = kernel_5bfdf1ff87a1470b8b16adac283098f7(___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, D, _lo_19644, _hi_19645, ___D_reached_19646_new_19672_in_dense_19716, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, G, _active_19665, __active_19665_nnz_count_19700, finch_size(___D_reached_19646_new_19672_alt_19713, 0), finch_size(___D_reached_19646_new_19672_alt_19713, 1))
                            __active_19665_use_dense_19701 = glam_release!(__active_19665_use_dense_19701, glam_args)
                            __active_19665_stored_19707 = glam_nnz(_active_19665, __active_19665_nnz_count_19700, 0)
                            __active_19665_stored_19708 = glam_nnz(_active_19665, __active_19665_nnz_count_19700, 1)
                            __active_19665_size_19709 = glam_size(_active_19665, 0)
                            __active_19665_size_19710 = glam_size(_active_19665, 1)
                            __active_19665_use_dense_19701 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19665_to_sparse_19711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_to_sparse_19711, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_f16a0351c0b848afac1f4e5f4c5b899b(__active_19665_stored_19707, __active_19665_stored_19708, __active_19665_size_19709, __active_19665_size_19710, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_use_dense_19701, __active_19665_to_sparse_19711)
                            __active_19665_size_19709 = glam_release!(__active_19665_size_19709, glam_args)
                            __active_19665_size_19710 = glam_release!(__active_19665_size_19710, glam_args)
                            __active_19665_stored_19707 = glam_release!(__active_19665_stored_19707, glam_args)
                            __active_19665_stored_19708 = glam_release!(__active_19665_stored_19708, glam_args)
                            if __active_19665_to_sparse_19711[]
                                __active_19665_to_sparse_19711 = glam_release!(__active_19665_to_sparse_19711, glam_args)
                                __active_19665_alt_19696 = glam_release!(__active_19665_alt_19696, glam_args)
                                __active_19665_alt_19696 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19665, 0), finch_size(_active_19665, 1), ))
                                (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_ed87271642714c228766329427aa9d8c(_active_19665, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_alt_19696, finch_size(_active_19665, 0), finch_size(_active_19665, 1))
                            else
                                __active_19665_to_sparse_19711 = glam_release!(__active_19665_to_sparse_19711, glam_args)
                            end
                        else
                            __active_19665_alt_19696 = glam_release!(__active_19665_alt_19696, glam_args)
                            __active_19665_alt_19696 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19646_new_19672_alt_19713, 0), finch_size(___D_reached_19646_new_19672_alt_19713, 1), ))
                            (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_164569ca31054d0280cccc51660989a5(___D_reached_19646_new_19672_alt_19713, __D_bucket_19632_prev_19664, D, _lo_19644, _hi_19645, ___D_reached_19646_new_19672_in_dense_19716, __D_reached_19646_new_19672, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _start_19631, G, __active_19665_alt_19696, finch_size(___D_reached_19646_new_19672_alt_19713, 0), finch_size(___D_reached_19646_new_19672_alt_19713, 1))
                        end
                    end
                    __active_19665_in_dense_19699 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_in_dense_19699, __active_19665_use_dense_19701, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_4e8f944661814569a6d08d59c9d6288c(__active_19665_use_dense_19701, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, __active_19665_in_dense_19699)
                    if __active_19665_use_dense_19701[]
                        __active_19665_use_dense_19701 = glam_release!(__active_19665_use_dense_19701, glam_args)
                        _changed_19673 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_in_dense_19699, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _changed_19673, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_5b8ca4b9f84841fca0b96c0ca8ff9433(_active_19665, D, _lo_19644, _hi_19645, __D_bucket_19632_prev_19664, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_in_dense_19699, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, G, _changed_19673, finch_size(_active_19665, 0), finch_size(_active_19665, 1))
                    else
                        __active_19665_use_dense_19701 = glam_release!(__active_19665_use_dense_19701, glam_args)
                        _changed_19673 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_bucket_19632_prev_19664, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_in_dense_19699, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _changed_19673, _delta_19630, _hi_19645, _lo_19644, _start_19631, D, G, ) = kernel_3b9af2db5db74774a3e89ad95f02b850(__active_19665_alt_19696, D, _lo_19644, _hi_19645, __D_bucket_19632_prev_19664, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_reached_19646_new_19672, __active_19665_in_dense_19699, _G_stored_19724, _G_stored_19737, _active_19665, _bucket_19642, _delta_19630, _start_19631, G, _changed_19673, finch_size(__active_19665_alt_19696, 0), finch_size(__active_19665_alt_19696, 1))
                    end
                end
                _changed_19673 = glam_release!(_changed_19673, glam_args)
                __active_19665_in_alt_19712 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_reached_19646_new_19672, __active_19665_alt_19696, __active_19665_in_alt_19712, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, D, G, ) = kernel_37a9125f756a4583a2adb8bb81a35d24(__active_19665_in_dense_19699, ___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_dense_19716, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, D, G, __active_19665_in_alt_19712)
                __D_bucket_19632_prev_19664 = glam_release!(__D_bucket_19632_prev_19664, glam_args)
                __active_19665_in_dense_19699 = glam_release!(__active_19665_in_dense_19699, glam_args)
                __active_19665_nnz_count_19700 = glam_release!(__active_19665_nnz_count_19700, glam_args)
                _active_19665 = glam_release!(_active_19665, glam_args)
                _hi_19645 = glam_release!(_hi_19645, glam_args)
                _lo_19644 = glam_release!(_lo_19644, glam_args)
                if __active_19665_in_alt_19712[]
                    __active_19665_in_alt_19712 = glam_release!(__active_19665_in_alt_19712, glam_args)
                else
                    __active_19665_in_alt_19712 = glam_release!(__active_19665_in_alt_19712, glam_args)
                end
                ___D_reached_19646_new_19672_in_alt_19744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19646_new_19672_alt_19713, ___D_reached_19646_new_19672_in_alt_19744, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, D, G, ) = kernel_4a7d44c6bed146e4a8e7ffa564250f8a(___D_reached_19646_new_19672_in_dense_19716, ___D_reached_19646_new_19672_alt_19713, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, D, G, ___D_reached_19646_new_19672_in_alt_19744)
                ___D_reached_19646_new_19672_in_dense_19716 = glam_release!(___D_reached_19646_new_19672_in_dense_19716, glam_args)
                if ___D_reached_19646_new_19672_in_alt_19744[]
                    ___D_reached_19646_new_19672_in_alt_19744 = glam_release!(___D_reached_19646_new_19672_in_alt_19744, glam_args)
                    ___D_reached_19646_new_19672_nnz_count_19717 = glam_release!(___D_reached_19646_new_19672_nnz_count_19717, glam_args)
                    __D_reached_19646_new_19672 = glam_release!(__D_reached_19646_new_19672, glam_args)
                    __D_reached_19646_new_19672 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19646_new_19672_alt_19713, 0), finch_size(___D_reached_19646_new_19672_alt_19713, 1), ))
                    ___D_reached_19646_new_19672_nnz_count_19717 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (___D_reached_19646_new_19672_alt_19713, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, D, G, ___D_reached_19646_new_19672_nnz_count_19717, ) = kernel_cb5f8c6f37b0423fb994f097eed98e4f(___D_reached_19646_new_19672_alt_19713, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _delta_19630, _start_19631, D, G, __D_reached_19646_new_19672, ___D_reached_19646_new_19672_nnz_count_19717, finch_size(___D_reached_19646_new_19672_alt_19713, 0), finch_size(___D_reached_19646_new_19672_alt_19713, 1))
                else
                    ___D_reached_19646_new_19672_in_alt_19744 = glam_release!(___D_reached_19646_new_19672_in_alt_19744, glam_args)
                end
                _remaining_19643 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19646_new_19672_alt_19713, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, _bucket_19642, _condition_19649, _delta_19630, _start_19631, D, G, ) = kernel_da0b1e82f0514578a10650b18550a9b9(_bucket_19642, D, _start_19631, _delta_19630, ___D_reached_19646_new_19672_alt_19713, __D_reached_19646_new_19672, __active_19665_alt_19696, _G_stored_19724, _G_stored_19737, G, _remaining_19643, _condition_19649, finch_size(D, 0), finch_size(D, 1))
                _remaining_19643 = glam_release!(_remaining_19643, glam_args)
            end
            _condition_19649 = glam_release!(_condition_19649, glam_args)
            ___D_reached_19646_new_19672_alt_19713 = glam_release!(___D_reached_19646_new_19672_alt_19713, glam_args)
            ___D_reached_19646_new_19672_nnz_count_19717 = glam_release!(___D_reached_19646_new_19672_nnz_count_19717, glam_args)
            __D_reached_19646_new_19672 = glam_release!(__D_reached_19646_new_19672, glam_args)
            __active_19665_alt_19696 = glam_release!(__active_19665_alt_19696, glam_args)
            _G_stored_19724 = glam_release!(_G_stored_19724, glam_args)
            _G_stored_19737 = glam_release!(_G_stored_19737, glam_args)
            _bucket_19642 = glam_release!(_bucket_19642, glam_args)
            _delta_19630 = glam_release!(_delta_19630, glam_args)
            _start_19631 = glam_release!(_start_19631, glam_args)
        else
            _condition_19661 = glam_release!(_condition_19661, glam_args)
            _G_L_19635 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_19638 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (_D_bucket_19632, _G_H_19638, _G_L_19635, _delta_19630, _init_arg_19633, _init_arg_19634, _start_19631, D, ) = kernel_5fcdc2660bc549b7b4e9533c71a7b44d(_delta_19630, G, _D_bucket_19632, _init_arg_19633, _init_arg_19634, _start_19631, D, _G_L_19635, _G_H_19638, finch_size(G, 0), finch_size(G, 1))
            _D_reached_19654 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19633[]) * Int(_init_arg_19634[]))), Int(_init_arg_19634[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19633[]) + 1)), zeros(Bool, Int(_init_arg_19633[]) * Int(_init_arg_19634[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19633[])))
            _init_arg_19633 = glam_release!(_init_arg_19633, glam_args)
            _init_arg_19634 = glam_release!(_init_arg_19634, glam_args)
            _bucket_19650 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_19651 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_19660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_19632, _D_reached_19654, _G_H_19638, _G_L_19635, _bucket_19650, _condition_19660, _delta_19630, _start_19631, D, ) = kernel_efb62a8f60794343b57c25b565c2cc4e(_D_bucket_19632, _D_reached_19654, _G_H_19638, _G_L_19635, _delta_19630, _start_19631, D, _bucket_19650, _remaining_19651, _condition_19660)
            _remaining_19651 = glam_release!(_remaining_19651, glam_args)
            _init_arg_19682 = glam_size(_D_bucket_19632, 0)
            _init_arg_19683 = glam_size(_D_bucket_19632, 1)
            _D_bucket_19632 = glam_release!(_D_bucket_19632, glam_args)
            _active_19667 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19682[]) * Int(_init_arg_19683[]))), Int(_init_arg_19683[])), Int(_init_arg_19682[])))
            _init_arg_19682 = glam_release!(_init_arg_19682, glam_args)
            _init_arg_19683 = glam_release!(_init_arg_19683, glam_args)
            __active_19667_nnz_count_19749 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19667_nnz_count_19749 = glam_release!(__active_19667_nnz_count_19749, glam_args)
            _init_arg_19686 = glam_size(_D_reached_19654, 0)
            _init_arg_19687 = glam_size(_D_reached_19654, 1)
            _D_reached_19654 = glam_release!(_D_reached_19654, glam_args)
            __D_reached_19654_new_19680 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19686[]) * Int(_init_arg_19687[]))), Int(_init_arg_19687[])), Int(_init_arg_19686[])))
            _init_arg_19686 = glam_release!(_init_arg_19686, glam_args)
            _init_arg_19687 = glam_release!(_init_arg_19687, glam_args)
            ___D_reached_19654_new_19680_nnz_count_19766 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19746 = glam_size(_active_19667, 0)
            _init_arg_19747 = glam_size(_active_19667, 1)
            _active_19667 = glam_release!(_active_19667, glam_args)
            __active_19667_alt_19745 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19746[]) * Int(_init_arg_19747[]))), Int(_init_arg_19747[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19746[]) + 1)), zeros(Bool, Int(_init_arg_19746[]) * Int(_init_arg_19747[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19746[])))
            _init_arg_19746 = glam_release!(_init_arg_19746, glam_args)
            _init_arg_19747 = glam_release!(_init_arg_19747, glam_args)
            _init_arg_19763 = glam_size(__D_reached_19654_new_19680, 0)
            _init_arg_19764 = glam_size(__D_reached_19654_new_19680, 1)
            ___D_reached_19654_new_19680_alt_19762 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19763[]) * Int(_init_arg_19764[]))), Int(_init_arg_19764[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19763[]) + 1)), zeros(Bool, Int(_init_arg_19763[]) * Int(_init_arg_19764[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19763[])))
            _init_arg_19763 = glam_release!(_init_arg_19763, glam_args)
            _init_arg_19764 = glam_release!(_init_arg_19764, glam_args)
            __G_L_19635_stored_19773 = glam_dimension_size(_G_L_19635, 1)
            __G_L_19635_stored_19786 = glam_dimension_size(_G_L_19635, 1)
            while _condition_19660[]
                _condition_19660 = glam_release!(_condition_19660, glam_args)
                _lo_19652 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_19653 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_19667 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_19632_prev_19666 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_19681 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19667_in_dense_19748 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_19654_new_19680_in_dense_19765 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_19667_nnz_count_19749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_in_dense_19748, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _changed_19681, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_nnz_count_19749, ) = kernel_ce1f32d41e66401a9ecd54f62e3de996(_start_19631, _bucket_19650, _delta_19630, D, ___D_reached_19654_new_19680_alt_19762, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _lo_19652, _hi_19653, _active_19667, __D_bucket_19632_prev_19666, _changed_19681, __active_19667_in_dense_19748, ___D_reached_19654_new_19680_in_dense_19765, __active_19667_nnz_count_19749, finch_size(D, 0), finch_size(D, 1))
                while _changed_19681[]
                    _changed_19681 = glam_release!(_changed_19681, glam_args)
                    ___D_reached_19654_new_19680_in_dense_19765 = glam_release!(___D_reached_19654_new_19680_in_dense_19765, glam_args)
                    if __active_19667_in_dense_19748[]
                        __active_19667_in_dense_19748 = glam_release!(__active_19667_in_dense_19748, glam_args)
                        ___D_reached_19654_new_19680_size_19768 = glam_size(__D_reached_19654_new_19680, 0)
                        ___D_reached_19654_new_19680_size_19769 = glam_size(__D_reached_19654_new_19680, 1)
                        __active_19667_stored_19770 = glam_nnz(_active_19667, __active_19667_nnz_count_19749, 0)
                        __active_19667_stored_19771 = glam_nnz(_active_19667, __active_19667_nnz_count_19749, 1)
                        __G_L_19635_size_19772 = glam_size(_G_L_19635, 0)
                        ___D_reached_19654_new_19680_est_19774 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19654_new_19680_use_dense_19767 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_use_dense_19767, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_82a05c5feb2f4afab8a4c42a4712fb01(__active_19667_stored_19770, __active_19667_stored_19771, __G_L_19635_size_19772, __G_L_19635_stored_19773, ___D_reached_19654_new_19680_size_19768, ___D_reached_19654_new_19680_size_19769, ___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_est_19774, ___D_reached_19654_new_19680_use_dense_19767)
                        ___D_reached_19654_new_19680_est_19774 = glam_release!(___D_reached_19654_new_19680_est_19774, glam_args)
                        ___D_reached_19654_new_19680_size_19768 = glam_release!(___D_reached_19654_new_19680_size_19768, glam_args)
                        ___D_reached_19654_new_19680_size_19769 = glam_release!(___D_reached_19654_new_19680_size_19769, glam_args)
                        __G_L_19635_size_19772 = glam_release!(__G_L_19635_size_19772, glam_args)
                        __active_19667_stored_19770 = glam_release!(__active_19667_stored_19770, glam_args)
                        __active_19667_stored_19771 = glam_release!(__active_19667_stored_19771, glam_args)
                        if ___D_reached_19654_new_19680_use_dense_19767[]
                            ___D_reached_19654_new_19680_nnz_count_19766 = glam_release!(___D_reached_19654_new_19680_nnz_count_19766, glam_args)
                            __D_reached_19654_new_19680 = glam_release!(__D_reached_19654_new_19680, glam_args)
                            __D_reached_19654_new_19680 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19667, 0), finch_size(_G_L_19635, 1), ))
                            ___D_reached_19654_new_19680_nnz_count_19766 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_nnz_count_19766, ) = kernel_7ebdf234b3b24ac6b743b36b3789917c(_active_19667, _G_L_19635, ___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, finch_size(_active_19667, 0), finch_size(_active_19667, 1), finch_size(_G_L_19635, 1))
                            ___D_reached_19654_new_19680_use_dense_19767 = glam_release!(___D_reached_19654_new_19680_use_dense_19767, glam_args)
                            ___D_reached_19654_new_19680_stored_19775 = glam_nnz(__D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, 0)
                            ___D_reached_19654_new_19680_stored_19776 = glam_nnz(__D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, 1)
                            ___D_reached_19654_new_19680_size_19777 = glam_size(__D_reached_19654_new_19680, 0)
                            ___D_reached_19654_new_19680_size_19778 = glam_size(__D_reached_19654_new_19680, 1)
                            ___D_reached_19654_new_19680_use_dense_19767 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19654_new_19680_to_sparse_19779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_to_sparse_19779, ___D_reached_19654_new_19680_use_dense_19767, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_4b07b8450177477d87268ea906dbcb34(___D_reached_19654_new_19680_stored_19775, ___D_reached_19654_new_19680_stored_19776, ___D_reached_19654_new_19680_size_19777, ___D_reached_19654_new_19680_size_19778, ___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_use_dense_19767, ___D_reached_19654_new_19680_to_sparse_19779)
                            ___D_reached_19654_new_19680_size_19777 = glam_release!(___D_reached_19654_new_19680_size_19777, glam_args)
                            ___D_reached_19654_new_19680_size_19778 = glam_release!(___D_reached_19654_new_19680_size_19778, glam_args)
                            ___D_reached_19654_new_19680_stored_19775 = glam_release!(___D_reached_19654_new_19680_stored_19775, glam_args)
                            ___D_reached_19654_new_19680_stored_19776 = glam_release!(___D_reached_19654_new_19680_stored_19776, glam_args)
                            if ___D_reached_19654_new_19680_to_sparse_19779[]
                                ___D_reached_19654_new_19680_to_sparse_19779 = glam_release!(___D_reached_19654_new_19680_to_sparse_19779, glam_args)
                                ___D_reached_19654_new_19680_alt_19762 = glam_release!(___D_reached_19654_new_19680_alt_19762, glam_args)
                                ___D_reached_19654_new_19680_alt_19762 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19654_new_19680, 0), finch_size(__D_reached_19654_new_19680, 1), ))
                                (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_use_dense_19767, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_4d03bc5f7a494095a579c05f0da9a286(__D_reached_19654_new_19680, ___D_reached_19654_new_19680_use_dense_19767, __D_bucket_19632_prev_19666, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_alt_19762, finch_size(__D_reached_19654_new_19680, 0), finch_size(__D_reached_19654_new_19680, 1))
                            else
                                ___D_reached_19654_new_19680_to_sparse_19779 = glam_release!(___D_reached_19654_new_19680_to_sparse_19779, glam_args)
                            end
                        else
                            ___D_reached_19654_new_19680_alt_19762 = glam_release!(___D_reached_19654_new_19680_alt_19762, glam_args)
                            ___D_reached_19654_new_19680_alt_19762 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19667, 0), finch_size(_G_L_19635, 1), ))
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_use_dense_19767, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_6f04dffd0f29437489d5c70ee96f2d53(_active_19667, _G_L_19635, ___D_reached_19654_new_19680_use_dense_19767, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_alt_19762, finch_size(_active_19667, 0), finch_size(_active_19667, 1), finch_size(_G_L_19635, 1))
                        end
                        ___D_reached_19654_new_19680_in_dense_19765 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_49667aca70da4f7aa1a8ea8f25620bf0(___D_reached_19654_new_19680_use_dense_19767, ___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_in_dense_19765)
                        ___D_reached_19654_new_19680_use_dense_19767 = glam_release!(___D_reached_19654_new_19680_use_dense_19767, glam_args)
                    else
                        __active_19667_in_dense_19748 = glam_release!(__active_19667_in_dense_19748, glam_args)
                        ___D_reached_19654_new_19680_size_19781 = glam_size(__D_reached_19654_new_19680, 0)
                        ___D_reached_19654_new_19680_size_19782 = glam_size(__D_reached_19654_new_19680, 1)
                        ___active_19667_alt_19745_size_19783 = glam_size(__active_19667_alt_19745, 0)
                        ___active_19667_alt_19745_stored_19784 = glam_dimension_size(__active_19667_alt_19745, 1)
                        __G_L_19635_size_19785 = glam_size(_G_L_19635, 0)
                        ___D_reached_19654_new_19680_est_19787 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_19654_new_19680_use_dense_19780 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_use_dense_19780, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_d4eeb24e51b04bfc9365ba587db685e0(___active_19667_alt_19745_size_19783, ___active_19667_alt_19745_stored_19784, __G_L_19635_size_19785, __G_L_19635_stored_19786, ___D_reached_19654_new_19680_size_19781, ___D_reached_19654_new_19680_size_19782, ___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_est_19787, ___D_reached_19654_new_19680_use_dense_19780)
                        ___D_reached_19654_new_19680_est_19787 = glam_release!(___D_reached_19654_new_19680_est_19787, glam_args)
                        ___D_reached_19654_new_19680_size_19781 = glam_release!(___D_reached_19654_new_19680_size_19781, glam_args)
                        ___D_reached_19654_new_19680_size_19782 = glam_release!(___D_reached_19654_new_19680_size_19782, glam_args)
                        ___active_19667_alt_19745_size_19783 = glam_release!(___active_19667_alt_19745_size_19783, glam_args)
                        ___active_19667_alt_19745_stored_19784 = glam_release!(___active_19667_alt_19745_stored_19784, glam_args)
                        __G_L_19635_size_19785 = glam_release!(__G_L_19635_size_19785, glam_args)
                        if ___D_reached_19654_new_19680_use_dense_19780[]
                            ___D_reached_19654_new_19680_nnz_count_19766 = glam_release!(___D_reached_19654_new_19680_nnz_count_19766, glam_args)
                            __D_reached_19654_new_19680 = glam_release!(__D_reached_19654_new_19680, glam_args)
                            __D_reached_19654_new_19680 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19667_alt_19745, 0), finch_size(_G_L_19635, 1), ))
                            ___D_reached_19654_new_19680_nnz_count_19766 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_nnz_count_19766, ) = kernel_de4c8d529ed34b4783b32417a269244a(__active_19667_alt_19745, _G_L_19635, ___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __G_L_19635_stored_19773, __G_L_19635_stored_19786, _G_H_19638, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, finch_size(__active_19667_alt_19745, 0), finch_size(__active_19667_alt_19745, 1), finch_size(_G_L_19635, 1))
                            ___D_reached_19654_new_19680_use_dense_19780 = glam_release!(___D_reached_19654_new_19680_use_dense_19780, glam_args)
                            ___D_reached_19654_new_19680_stored_19788 = glam_nnz(__D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, 0)
                            ___D_reached_19654_new_19680_stored_19789 = glam_nnz(__D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, 1)
                            ___D_reached_19654_new_19680_size_19790 = glam_size(__D_reached_19654_new_19680, 0)
                            ___D_reached_19654_new_19680_size_19791 = glam_size(__D_reached_19654_new_19680, 1)
                            ___D_reached_19654_new_19680_use_dense_19780 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_19654_new_19680_to_sparse_19792 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_to_sparse_19792, ___D_reached_19654_new_19680_use_dense_19780, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_4b07b8450177477d87268ea906dbcb34(___D_reached_19654_new_19680_stored_19788, ___D_reached_19654_new_19680_stored_19789, ___D_reached_19654_new_19680_size_19790, ___D_reached_19654_new_19680_size_19791, ___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_use_dense_19780, ___D_reached_19654_new_19680_to_sparse_19792)
                            ___D_reached_19654_new_19680_size_19790 = glam_release!(___D_reached_19654_new_19680_size_19790, glam_args)
                            ___D_reached_19654_new_19680_size_19791 = glam_release!(___D_reached_19654_new_19680_size_19791, glam_args)
                            ___D_reached_19654_new_19680_stored_19788 = glam_release!(___D_reached_19654_new_19680_stored_19788, glam_args)
                            ___D_reached_19654_new_19680_stored_19789 = glam_release!(___D_reached_19654_new_19680_stored_19789, glam_args)
                            if ___D_reached_19654_new_19680_to_sparse_19792[]
                                ___D_reached_19654_new_19680_to_sparse_19792 = glam_release!(___D_reached_19654_new_19680_to_sparse_19792, glam_args)
                                ___D_reached_19654_new_19680_alt_19762 = glam_release!(___D_reached_19654_new_19680_alt_19762, glam_args)
                                ___D_reached_19654_new_19680_alt_19762 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19654_new_19680, 0), finch_size(__D_reached_19654_new_19680, 1), ))
                                (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_use_dense_19780, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_4d03bc5f7a494095a579c05f0da9a286(__D_reached_19654_new_19680, ___D_reached_19654_new_19680_use_dense_19780, __D_bucket_19632_prev_19666, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_alt_19762, finch_size(__D_reached_19654_new_19680, 0), finch_size(__D_reached_19654_new_19680, 1))
                            else
                                ___D_reached_19654_new_19680_to_sparse_19792 = glam_release!(___D_reached_19654_new_19680_to_sparse_19792, glam_args)
                            end
                        else
                            ___D_reached_19654_new_19680_alt_19762 = glam_release!(___D_reached_19654_new_19680_alt_19762, glam_args)
                            ___D_reached_19654_new_19680_alt_19762 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19667_alt_19745, 0), finch_size(_G_L_19635, 1), ))
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_use_dense_19780, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_cd754f2977694503988fc1e0b6e682b8(__active_19667_alt_19745, _G_L_19635, ___D_reached_19654_new_19680_use_dense_19780, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, _G_H_19638, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_alt_19762, finch_size(__active_19667_alt_19745, 0), finch_size(__active_19667_alt_19745, 1), finch_size(_G_L_19635, 1))
                        end
                        ___D_reached_19654_new_19680_in_dense_19765 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_49667aca70da4f7aa1a8ea8f25620bf0(___D_reached_19654_new_19680_use_dense_19780, ___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_in_dense_19765)
                        ___D_reached_19654_new_19680_use_dense_19780 = glam_release!(___D_reached_19654_new_19680_use_dense_19780, glam_args)
                    end
                    if ___D_reached_19654_new_19680_in_dense_19765[]
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_df87b5c80355410e86f9215a1cc9333b(D, __D_reached_19654_new_19680, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, finch_size(D, 0), finch_size(D, 1))
                        __active_19667_size_19751 = glam_size(_active_19667, 0)
                        __active_19667_size_19752 = glam_size(_active_19667, 1)
                        ___D_reached_19654_new_19680_stored_19753 = glam_nnz(__D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, 0)
                        ___D_reached_19654_new_19680_stored_19754 = glam_nnz(__D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, 1)
                        __active_19667_est_19755 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19667_use_dense_19750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_4d32d125d99d46adad9e80754ba47e9d(___D_reached_19654_new_19680_stored_19753, ___D_reached_19654_new_19680_stored_19754, __active_19667_size_19751, __active_19667_size_19752, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_est_19755, __active_19667_use_dense_19750)
                        ___D_reached_19654_new_19680_stored_19753 = glam_release!(___D_reached_19654_new_19680_stored_19753, glam_args)
                        ___D_reached_19654_new_19680_stored_19754 = glam_release!(___D_reached_19654_new_19680_stored_19754, glam_args)
                        __active_19667_est_19755 = glam_release!(__active_19667_est_19755, glam_args)
                        __active_19667_size_19751 = glam_release!(__active_19667_size_19751, glam_args)
                        __active_19667_size_19752 = glam_release!(__active_19667_size_19752, glam_args)
                        if __active_19667_use_dense_19750[]
                            __active_19667_nnz_count_19749 = glam_release!(__active_19667_nnz_count_19749, glam_args)
                            _active_19667 = glam_release!(_active_19667, glam_args)
                            _active_19667 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_19654_new_19680, 0), finch_size(__D_reached_19654_new_19680, 1), ))
                            __active_19667_nnz_count_19749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_nnz_count_19749, ) = kernel_d3afed58bce04b5b802ee3cc35d3e614(__D_reached_19654_new_19680, __D_bucket_19632_prev_19666, D, _lo_19652, _hi_19653, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _start_19631, _active_19667, __active_19667_nnz_count_19749, finch_size(__D_reached_19654_new_19680, 0), finch_size(__D_reached_19654_new_19680, 1))
                            __active_19667_use_dense_19750 = glam_release!(__active_19667_use_dense_19750, glam_args)
                            __active_19667_stored_19756 = glam_nnz(_active_19667, __active_19667_nnz_count_19749, 0)
                            __active_19667_stored_19757 = glam_nnz(_active_19667, __active_19667_nnz_count_19749, 1)
                            __active_19667_size_19758 = glam_size(_active_19667, 0)
                            __active_19667_size_19759 = glam_size(_active_19667, 1)
                            __active_19667_use_dense_19750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19667_to_sparse_19760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_to_sparse_19760, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_ba97d90dac4f4e19ba955c37779af333(__active_19667_stored_19756, __active_19667_stored_19757, __active_19667_size_19758, __active_19667_size_19759, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_use_dense_19750, __active_19667_to_sparse_19760)
                            __active_19667_size_19758 = glam_release!(__active_19667_size_19758, glam_args)
                            __active_19667_size_19759 = glam_release!(__active_19667_size_19759, glam_args)
                            __active_19667_stored_19756 = glam_release!(__active_19667_stored_19756, glam_args)
                            __active_19667_stored_19757 = glam_release!(__active_19667_stored_19757, glam_args)
                            if __active_19667_to_sparse_19760[]
                                __active_19667_to_sparse_19760 = glam_release!(__active_19667_to_sparse_19760, glam_args)
                                __active_19667_alt_19745 = glam_release!(__active_19667_alt_19745, glam_args)
                                __active_19667_alt_19745 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19667, 0), finch_size(_active_19667, 1), ))
                                (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_d62fed58eb554ddf91413ce4dd2e5daa(_active_19667, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_alt_19745, finch_size(_active_19667, 0), finch_size(_active_19667, 1))
                            else
                                __active_19667_to_sparse_19760 = glam_release!(__active_19667_to_sparse_19760, glam_args)
                            end
                        else
                            __active_19667_alt_19745 = glam_release!(__active_19667_alt_19745, glam_args)
                            __active_19667_alt_19745 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19654_new_19680, 0), finch_size(__D_reached_19654_new_19680, 1), ))
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_ac7962cfb0584769831f2acf3f9b0586(__D_reached_19654_new_19680, __D_bucket_19632_prev_19666, D, _lo_19652, _hi_19653, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _start_19631, __active_19667_alt_19745, finch_size(__D_reached_19654_new_19680, 0), finch_size(__D_reached_19654_new_19680, 1))
                        end
                    else
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_4d7a5b4ff0de40c0bfeeddecb0e37502(D, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, finch_size(D, 0), finch_size(D, 1))
                        __active_19667_size_19751 = glam_size(_active_19667, 0)
                        __active_19667_size_19752 = glam_size(_active_19667, 1)
                        ___D_reached_19654_new_19680_stored_19753 = glam_dimension_size(___D_reached_19654_new_19680_alt_19762, 0)
                        ___D_reached_19654_new_19680_stored_19754 = glam_dimension_size(___D_reached_19654_new_19680_alt_19762, 1)
                        __active_19667_est_19755 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_19667_use_dense_19750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_4d32d125d99d46adad9e80754ba47e9d(___D_reached_19654_new_19680_stored_19753, ___D_reached_19654_new_19680_stored_19754, __active_19667_size_19751, __active_19667_size_19752, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_est_19755, __active_19667_use_dense_19750)
                        ___D_reached_19654_new_19680_stored_19753 = glam_release!(___D_reached_19654_new_19680_stored_19753, glam_args)
                        ___D_reached_19654_new_19680_stored_19754 = glam_release!(___D_reached_19654_new_19680_stored_19754, glam_args)
                        __active_19667_est_19755 = glam_release!(__active_19667_est_19755, glam_args)
                        __active_19667_size_19751 = glam_release!(__active_19667_size_19751, glam_args)
                        __active_19667_size_19752 = glam_release!(__active_19667_size_19752, glam_args)
                        if __active_19667_use_dense_19750[]
                            __active_19667_nnz_count_19749 = glam_release!(__active_19667_nnz_count_19749, glam_args)
                            _active_19667 = glam_release!(_active_19667, glam_args)
                            _active_19667 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19654_new_19680_alt_19762, 0), finch_size(___D_reached_19654_new_19680_alt_19762, 1), ))
                            __active_19667_nnz_count_19749 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_nnz_count_19749, ) = kernel_9cf55b609ab84624bb34dd0b218f8621(___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, D, _lo_19652, _hi_19653, ___D_reached_19654_new_19680_in_dense_19765, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _start_19631, _active_19667, __active_19667_nnz_count_19749, finch_size(___D_reached_19654_new_19680_alt_19762, 0), finch_size(___D_reached_19654_new_19680_alt_19762, 1))
                            __active_19667_use_dense_19750 = glam_release!(__active_19667_use_dense_19750, glam_args)
                            __active_19667_stored_19756 = glam_nnz(_active_19667, __active_19667_nnz_count_19749, 0)
                            __active_19667_stored_19757 = glam_nnz(_active_19667, __active_19667_nnz_count_19749, 1)
                            __active_19667_size_19758 = glam_size(_active_19667, 0)
                            __active_19667_size_19759 = glam_size(_active_19667, 1)
                            __active_19667_use_dense_19750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_19667_to_sparse_19760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_to_sparse_19760, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_ba97d90dac4f4e19ba955c37779af333(__active_19667_stored_19756, __active_19667_stored_19757, __active_19667_size_19758, __active_19667_size_19759, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_use_dense_19750, __active_19667_to_sparse_19760)
                            __active_19667_size_19758 = glam_release!(__active_19667_size_19758, glam_args)
                            __active_19667_size_19759 = glam_release!(__active_19667_size_19759, glam_args)
                            __active_19667_stored_19756 = glam_release!(__active_19667_stored_19756, glam_args)
                            __active_19667_stored_19757 = glam_release!(__active_19667_stored_19757, glam_args)
                            if __active_19667_to_sparse_19760[]
                                __active_19667_to_sparse_19760 = glam_release!(__active_19667_to_sparse_19760, glam_args)
                                __active_19667_alt_19745 = glam_release!(__active_19667_alt_19745, glam_args)
                                __active_19667_alt_19745 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19667, 0), finch_size(_active_19667, 1), ))
                                (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_d62fed58eb554ddf91413ce4dd2e5daa(_active_19667, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_alt_19745, finch_size(_active_19667, 0), finch_size(_active_19667, 1))
                            else
                                __active_19667_to_sparse_19760 = glam_release!(__active_19667_to_sparse_19760, glam_args)
                            end
                        else
                            __active_19667_alt_19745 = glam_release!(__active_19667_alt_19745, glam_args)
                            __active_19667_alt_19745 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19654_new_19680_alt_19762, 0), finch_size(___D_reached_19654_new_19680_alt_19762, 1), ))
                            (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_aef50be2faf04805877b87c09930fd4c(___D_reached_19654_new_19680_alt_19762, __D_bucket_19632_prev_19666, D, _lo_19652, _hi_19653, ___D_reached_19654_new_19680_in_dense_19765, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _start_19631, __active_19667_alt_19745, finch_size(___D_reached_19654_new_19680_alt_19762, 0), finch_size(___D_reached_19654_new_19680_alt_19762, 1))
                        end
                    end
                    __active_19667_in_dense_19748 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_in_dense_19748, __active_19667_use_dense_19750, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_e34ddcc190c14d71ad3858c9a6e18832(__active_19667_use_dense_19750, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_in_dense_19748)
                    if __active_19667_use_dense_19750[]
                        __active_19667_use_dense_19750 = glam_release!(__active_19667_use_dense_19750, glam_args)
                        _changed_19681 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_in_dense_19748, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _changed_19681, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_f19e41f331a042c9ab9a18d0aeb4c024(_active_19667, D, _lo_19652, _hi_19653, __D_bucket_19632_prev_19666, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_in_dense_19748, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _start_19631, _changed_19681, finch_size(_active_19667, 0), finch_size(_active_19667, 1))
                    else
                        __active_19667_use_dense_19750 = glam_release!(__active_19667_use_dense_19750, glam_args)
                        _changed_19681 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_bucket_19632_prev_19666, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_in_dense_19748, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _changed_19681, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_299b4c853870434987a3b1e09154a57f(__active_19667_alt_19745, D, _lo_19652, _hi_19653, __D_bucket_19632_prev_19666, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_in_dense_19748, _G_H_19638, _G_L_19635, _active_19667, _bucket_19650, _delta_19630, _start_19631, _changed_19681, finch_size(__active_19667_alt_19745, 0), finch_size(__active_19667_alt_19745, 1))
                    end
                end
                _changed_19681 = glam_release!(_changed_19681, glam_args)
                __active_19667_in_alt_19761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, __active_19667_in_alt_19761, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_8dae227911fc4a5a8b807fcbe3f63315(__active_19667_in_dense_19748, ___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_dense_19765, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __active_19667_in_alt_19761)
                __D_bucket_19632_prev_19666 = glam_release!(__D_bucket_19632_prev_19666, glam_args)
                __active_19667_in_dense_19748 = glam_release!(__active_19667_in_dense_19748, glam_args)
                __active_19667_nnz_count_19749 = glam_release!(__active_19667_nnz_count_19749, glam_args)
                _active_19667 = glam_release!(_active_19667, glam_args)
                if __active_19667_in_alt_19761[]
                    __active_19667_in_alt_19761 = glam_release!(__active_19667_in_alt_19761, glam_args)
                else
                    __active_19667_in_alt_19761 = glam_release!(__active_19667_in_alt_19761, glam_args)
                end
                ___D_reached_19654_new_19680_in_alt_19793 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19654_new_19680_alt_19762, ___D_reached_19654_new_19680_in_alt_19793, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ) = kernel_05bdfadeb67842e28ac0bdb9ac01820d(___D_reached_19654_new_19680_in_dense_19765, ___D_reached_19654_new_19680_alt_19762, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_in_alt_19793)
                ___D_reached_19654_new_19680_in_dense_19765 = glam_release!(___D_reached_19654_new_19680_in_dense_19765, glam_args)
                if ___D_reached_19654_new_19680_in_alt_19793[]
                    ___D_reached_19654_new_19680_in_alt_19793 = glam_release!(___D_reached_19654_new_19680_in_alt_19793, glam_args)
                    ___D_reached_19654_new_19680_nnz_count_19766 = glam_release!(___D_reached_19654_new_19680_nnz_count_19766, glam_args)
                    __D_reached_19654_new_19680 = glam_release!(__D_reached_19654_new_19680, glam_args)
                    __D_reached_19654_new_19680 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_19654_new_19680_alt_19762, 0), finch_size(___D_reached_19654_new_19680_alt_19762, 1), ))
                    ___D_reached_19654_new_19680_nnz_count_19766 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (___D_reached_19654_new_19680_alt_19762, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, ___D_reached_19654_new_19680_nnz_count_19766, ) = kernel_260b08086921421aa6cb5f151ba13a2b(___D_reached_19654_new_19680_alt_19762, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _bucket_19650, _delta_19630, _hi_19653, _lo_19652, _start_19631, D, __D_reached_19654_new_19680, ___D_reached_19654_new_19680_nnz_count_19766, finch_size(___D_reached_19654_new_19680_alt_19762, 0), finch_size(___D_reached_19654_new_19680_alt_19762, 1))
                else
                    ___D_reached_19654_new_19680_in_alt_19793 = glam_release!(___D_reached_19654_new_19680_in_alt_19793, glam_args)
                end
                _D_bucket_19632 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_19657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_19651 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_19660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_19654_new_19680_alt_19762, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_H_19638, _G_L_19635, _bucket_19650, _condition_19660, _delta_19630, _start_19631, D, ) = kernel_a345c3227c424300bde698dd206dd0a8(D, _lo_19652, _hi_19653, _G_H_19638, _bucket_19650, _start_19631, _delta_19630, ___D_reached_19654_new_19680_alt_19762, __D_reached_19654_new_19680, __G_L_19635_stored_19773, __G_L_19635_stored_19786, __active_19667_alt_19745, _G_L_19635, _D_bucket_19632, _D_reached_heavy_19657, _remaining_19651, _condition_19660, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_19632 = glam_release!(_D_bucket_19632, glam_args)
                _D_reached_heavy_19657 = glam_release!(_D_reached_heavy_19657, glam_args)
                _hi_19653 = glam_release!(_hi_19653, glam_args)
                _lo_19652 = glam_release!(_lo_19652, glam_args)
                _remaining_19651 = glam_release!(_remaining_19651, glam_args)
            end
            _condition_19660 = glam_release!(_condition_19660, glam_args)
            ___D_reached_19654_new_19680_alt_19762 = glam_release!(___D_reached_19654_new_19680_alt_19762, glam_args)
            ___D_reached_19654_new_19680_nnz_count_19766 = glam_release!(___D_reached_19654_new_19680_nnz_count_19766, glam_args)
            __D_reached_19654_new_19680 = glam_release!(__D_reached_19654_new_19680, glam_args)
            __G_L_19635_stored_19773 = glam_release!(__G_L_19635_stored_19773, glam_args)
            __G_L_19635_stored_19786 = glam_release!(__G_L_19635_stored_19786, glam_args)
            __active_19667_alt_19745 = glam_release!(__active_19667_alt_19745, glam_args)
            _G_H_19638 = glam_release!(_G_H_19638, glam_args)
            _G_L_19635 = glam_release!(_G_L_19635, glam_args)
            _bucket_19650 = glam_release!(_bucket_19650, glam_args)
            _delta_19630 = glam_release!(_delta_19630, glam_args)
            _start_19631 = glam_release!(_start_19631, glam_args)
        end
    else
        _condition_19663 = glam_release!(_condition_19663, glam_args)
        _active_19671 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _D_prev_19670 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        __active_19671_nnz_count_19798 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        (_D_prev_19670, _active_19671, D, D_new, G, __active_19671_nnz_count_19798, ) = kernel_fc6fa397a30c4e99ae60607c993c4613(D, D_new, G, _active_19671, _D_prev_19670, __active_19671_nnz_count_19798, finch_size(D, 0), finch_size(D, 1))
        _init_arg_19694 = glam_size(D_new, 0)
        _init_arg_19695 = glam_size(D_new, 1)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_19688 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19694[]) * Int(_init_arg_19695[]))), Int(_init_arg_19695[])), Int(_init_arg_19694[])))
        _init_arg_19694 = glam_release!(_init_arg_19694, glam_args)
        _init_arg_19695 = glam_release!(_init_arg_19695, glam_args)
        __D_new_new_19688_nnz_count_19817 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_19689 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_new_new_19688, _D_prev_19670, _active_19671, _changed_19689, D, G, ) = kernel_88faba59c98a4d77b10f77ba05c20dc7(_D_new_new_19688, _D_prev_19670, _active_19671, D, G, _changed_19689)
        _init_arg_19795 = glam_size(_active_19671, 0)
        _init_arg_19796 = glam_size(_active_19671, 1)
        __active_19671_alt_19794 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19795[]) * Int(_init_arg_19796[]))), Int(_init_arg_19796[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19795[]) + 1)), zeros(Bool, Int(_init_arg_19795[]) * Int(_init_arg_19796[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19795[])))
        _init_arg_19795 = glam_release!(_init_arg_19795, glam_args)
        _init_arg_19796 = glam_release!(_init_arg_19796, glam_args)
        __active_19671_in_dense_19797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_19671_alt_19794, __active_19671_in_dense_19797, _D_new_new_19688, _D_prev_19670, _active_19671, _changed_19689, D, G, ) = kernel_ef98ac3abd764bfda816a05da981f516(__active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _active_19671, _changed_19689, D, G, __active_19671_in_dense_19797)
        _init_arg_19814 = glam_size(_D_new_new_19688, 0)
        _init_arg_19815 = glam_size(_D_new_new_19688, 1)
        __D_new_new_19688_alt_19813 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19814[]) * Int(_init_arg_19815[]))), Int(_init_arg_19815[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19814[]) + 1)), zeros(Bool, Int(_init_arg_19814[]) * Int(_init_arg_19815[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19814[])))
        _init_arg_19814 = glam_release!(_init_arg_19814, glam_args)
        _init_arg_19815 = glam_release!(_init_arg_19815, glam_args)
        __D_new_new_19688_in_dense_19816 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_in_dense_19797, _D_new_new_19688, _D_prev_19670, _active_19671, _changed_19689, D, G, ) = kernel_c3f879f3c9f84a3ab2bc7be526be876a(__D_new_new_19688_alt_19813, __active_19671_alt_19794, __active_19671_in_dense_19797, _D_new_new_19688, _D_prev_19670, _active_19671, _changed_19689, D, G, __D_new_new_19688_in_dense_19816)
        _G_stored_19824 = glam_dimension_size(G, 1)
        _G_stored_19837 = glam_dimension_size(G, 1)
        while _changed_19689[]
            _changed_19689 = glam_release!(_changed_19689, glam_args)
            __D_new_new_19688_in_dense_19816 = glam_release!(__D_new_new_19688_in_dense_19816, glam_args)
            if __active_19671_in_dense_19797[]
                __active_19671_in_dense_19797 = glam_release!(__active_19671_in_dense_19797, glam_args)
                __D_new_new_19688_size_19819 = glam_size(_D_new_new_19688, 0)
                __D_new_new_19688_size_19820 = glam_size(_D_new_new_19688, 1)
                __active_19671_stored_19821 = glam_nnz(_active_19671, __active_19671_nnz_count_19798, 0)
                __active_19671_stored_19822 = glam_nnz(_active_19671, __active_19671_nnz_count_19798, 1)
                _G_size_19823 = glam_size(G, 0)
                __D_new_new_19688_est_19825 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_19688_use_dense_19818 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19688_alt_19813, __D_new_new_19688_use_dense_19818, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_7f0cdb2d75744f9196122f313c1b1b58(__active_19671_stored_19821, __active_19671_stored_19822, _G_size_19823, _G_stored_19824, __D_new_new_19688_size_19819, __D_new_new_19688_size_19820, __D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_est_19825, __D_new_new_19688_use_dense_19818)
                __D_new_new_19688_est_19825 = glam_release!(__D_new_new_19688_est_19825, glam_args)
                __D_new_new_19688_size_19819 = glam_release!(__D_new_new_19688_size_19819, glam_args)
                __D_new_new_19688_size_19820 = glam_release!(__D_new_new_19688_size_19820, glam_args)
                __active_19671_stored_19821 = glam_release!(__active_19671_stored_19821, glam_args)
                __active_19671_stored_19822 = glam_release!(__active_19671_stored_19822, glam_args)
                _G_size_19823 = glam_release!(_G_size_19823, glam_args)
                if __D_new_new_19688_use_dense_19818[]
                    __D_new_new_19688_nnz_count_19817 = glam_release!(__D_new_new_19688_nnz_count_19817, glam_args)
                    _D_new_new_19688 = glam_release!(_D_new_new_19688, glam_args)
                    _D_new_new_19688 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_19671, 0), finch_size(G, 1), ))
                    __D_new_new_19688_nnz_count_19817 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_nnz_count_19817, ) = kernel_efb2565e51b841629ba682cf17941a86(_active_19671, G, __D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_prev_19670, _G_stored_19824, _G_stored_19837, D, _D_new_new_19688, __D_new_new_19688_nnz_count_19817, finch_size(_active_19671, 0), finch_size(_active_19671, 1), finch_size(G, 1))
                    __D_new_new_19688_use_dense_19818 = glam_release!(__D_new_new_19688_use_dense_19818, glam_args)
                    __D_new_new_19688_stored_19826 = glam_nnz(_D_new_new_19688, __D_new_new_19688_nnz_count_19817, 0)
                    __D_new_new_19688_stored_19827 = glam_nnz(_D_new_new_19688, __D_new_new_19688_nnz_count_19817, 1)
                    __D_new_new_19688_size_19828 = glam_size(_D_new_new_19688, 0)
                    __D_new_new_19688_size_19829 = glam_size(_D_new_new_19688, 1)
                    __D_new_new_19688_use_dense_19818 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_19688_to_sparse_19830 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_to_sparse_19830, __D_new_new_19688_use_dense_19818, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_9cfb3c0b147e41ce9ed9dac683b282d2(__D_new_new_19688_stored_19826, __D_new_new_19688_stored_19827, __D_new_new_19688_size_19828, __D_new_new_19688_size_19829, __D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_use_dense_19818, __D_new_new_19688_to_sparse_19830)
                    __D_new_new_19688_size_19828 = glam_release!(__D_new_new_19688_size_19828, glam_args)
                    __D_new_new_19688_size_19829 = glam_release!(__D_new_new_19688_size_19829, glam_args)
                    __D_new_new_19688_stored_19826 = glam_release!(__D_new_new_19688_stored_19826, glam_args)
                    __D_new_new_19688_stored_19827 = glam_release!(__D_new_new_19688_stored_19827, glam_args)
                    if __D_new_new_19688_to_sparse_19830[]
                        __D_new_new_19688_to_sparse_19830 = glam_release!(__D_new_new_19688_to_sparse_19830, glam_args)
                        __D_new_new_19688_alt_19813 = glam_release!(__D_new_new_19688_alt_19813, glam_args)
                        __D_new_new_19688_alt_19813 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19688, 0), finch_size(_D_new_new_19688, 1), ))
                        (__D_new_new_19688_alt_19813, __D_new_new_19688_use_dense_19818, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_d897893fbd444312bc5260a1ba331146(_D_new_new_19688, __D_new_new_19688_use_dense_19818, __active_19671_alt_19794, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_alt_19813, finch_size(_D_new_new_19688, 0), finch_size(_D_new_new_19688, 1))
                    else
                        __D_new_new_19688_to_sparse_19830 = glam_release!(__D_new_new_19688_to_sparse_19830, glam_args)
                    end
                else
                    __D_new_new_19688_alt_19813 = glam_release!(__D_new_new_19688_alt_19813, glam_args)
                    __D_new_new_19688_alt_19813 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19671, 0), finch_size(G, 1), ))
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_use_dense_19818, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_3f53b99839294676bb09700ce429a8f8(_active_19671, G, __D_new_new_19688_use_dense_19818, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, D, __D_new_new_19688_alt_19813, finch_size(_active_19671, 0), finch_size(_active_19671, 1), finch_size(G, 1))
                end
                __D_new_new_19688_in_dense_19816 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_7aea8ab9aa53421d9ebaa1d2323fd226(__D_new_new_19688_use_dense_19818, __D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_in_dense_19816)
                __D_new_new_19688_use_dense_19818 = glam_release!(__D_new_new_19688_use_dense_19818, glam_args)
            else
                __active_19671_in_dense_19797 = glam_release!(__active_19671_in_dense_19797, glam_args)
                __D_new_new_19688_size_19832 = glam_size(_D_new_new_19688, 0)
                __D_new_new_19688_size_19833 = glam_size(_D_new_new_19688, 1)
                ___active_19671_alt_19794_size_19834 = glam_size(__active_19671_alt_19794, 0)
                ___active_19671_alt_19794_stored_19835 = glam_dimension_size(__active_19671_alt_19794, 1)
                _G_size_19836 = glam_size(G, 0)
                __D_new_new_19688_est_19838 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_19688_use_dense_19831 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19688_alt_19813, __D_new_new_19688_use_dense_19831, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_ac3426f226be410bb0fa212c9979d049(___active_19671_alt_19794_size_19834, ___active_19671_alt_19794_stored_19835, _G_size_19836, _G_stored_19837, __D_new_new_19688_size_19832, __D_new_new_19688_size_19833, __D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _active_19671, D, G, __D_new_new_19688_est_19838, __D_new_new_19688_use_dense_19831)
                ___active_19671_alt_19794_size_19834 = glam_release!(___active_19671_alt_19794_size_19834, glam_args)
                ___active_19671_alt_19794_stored_19835 = glam_release!(___active_19671_alt_19794_stored_19835, glam_args)
                __D_new_new_19688_est_19838 = glam_release!(__D_new_new_19688_est_19838, glam_args)
                __D_new_new_19688_size_19832 = glam_release!(__D_new_new_19688_size_19832, glam_args)
                __D_new_new_19688_size_19833 = glam_release!(__D_new_new_19688_size_19833, glam_args)
                _G_size_19836 = glam_release!(_G_size_19836, glam_args)
                if __D_new_new_19688_use_dense_19831[]
                    __D_new_new_19688_nnz_count_19817 = glam_release!(__D_new_new_19688_nnz_count_19817, glam_args)
                    _D_new_new_19688 = glam_release!(_D_new_new_19688, glam_args)
                    _D_new_new_19688 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_19671_alt_19794, 0), finch_size(G, 1), ))
                    __D_new_new_19688_nnz_count_19817 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_nnz_count_19817, ) = kernel_5241f986eddc42bcac0d4a16261a912f(__active_19671_alt_19794, G, __D_new_new_19688_alt_19813, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, _D_new_new_19688, __D_new_new_19688_nnz_count_19817, finch_size(__active_19671_alt_19794, 0), finch_size(__active_19671_alt_19794, 1), finch_size(G, 1))
                    __D_new_new_19688_use_dense_19831 = glam_release!(__D_new_new_19688_use_dense_19831, glam_args)
                    __D_new_new_19688_stored_19839 = glam_nnz(_D_new_new_19688, __D_new_new_19688_nnz_count_19817, 0)
                    __D_new_new_19688_stored_19840 = glam_nnz(_D_new_new_19688, __D_new_new_19688_nnz_count_19817, 1)
                    __D_new_new_19688_size_19841 = glam_size(_D_new_new_19688, 0)
                    __D_new_new_19688_size_19842 = glam_size(_D_new_new_19688, 1)
                    __D_new_new_19688_use_dense_19831 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_19688_to_sparse_19843 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_to_sparse_19843, __D_new_new_19688_use_dense_19831, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_9cfb3c0b147e41ce9ed9dac683b282d2(__D_new_new_19688_stored_19839, __D_new_new_19688_stored_19840, __D_new_new_19688_size_19841, __D_new_new_19688_size_19842, __D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_use_dense_19831, __D_new_new_19688_to_sparse_19843)
                    __D_new_new_19688_size_19841 = glam_release!(__D_new_new_19688_size_19841, glam_args)
                    __D_new_new_19688_size_19842 = glam_release!(__D_new_new_19688_size_19842, glam_args)
                    __D_new_new_19688_stored_19839 = glam_release!(__D_new_new_19688_stored_19839, glam_args)
                    __D_new_new_19688_stored_19840 = glam_release!(__D_new_new_19688_stored_19840, glam_args)
                    if __D_new_new_19688_to_sparse_19843[]
                        __D_new_new_19688_to_sparse_19843 = glam_release!(__D_new_new_19688_to_sparse_19843, glam_args)
                        __D_new_new_19688_alt_19813 = glam_release!(__D_new_new_19688_alt_19813, glam_args)
                        __D_new_new_19688_alt_19813 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19688, 0), finch_size(_D_new_new_19688, 1), ))
                        (__D_new_new_19688_alt_19813, __D_new_new_19688_use_dense_19831, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_d897893fbd444312bc5260a1ba331146(_D_new_new_19688, __D_new_new_19688_use_dense_19831, __active_19671_alt_19794, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_alt_19813, finch_size(_D_new_new_19688, 0), finch_size(_D_new_new_19688, 1))
                    else
                        __D_new_new_19688_to_sparse_19843 = glam_release!(__D_new_new_19688_to_sparse_19843, glam_args)
                    end
                else
                    __D_new_new_19688_alt_19813 = glam_release!(__D_new_new_19688_alt_19813, glam_args)
                    __D_new_new_19688_alt_19813 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19671_alt_19794, 0), finch_size(G, 1), ))
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_use_dense_19831, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_88dc914597994b0bb03413237b01151b(__active_19671_alt_19794, G, __D_new_new_19688_use_dense_19831, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, __D_new_new_19688_alt_19813, finch_size(__active_19671_alt_19794, 0), finch_size(__active_19671_alt_19794, 1), finch_size(G, 1))
                end
                __D_new_new_19688_in_dense_19816 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_7aea8ab9aa53421d9ebaa1d2323fd226(__D_new_new_19688_use_dense_19831, __D_new_new_19688_alt_19813, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __D_new_new_19688_in_dense_19816)
                __D_new_new_19688_use_dense_19831 = glam_release!(__D_new_new_19688_use_dense_19831, glam_args)
            end
            if __D_new_new_19688_in_dense_19816[]
                (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_425e92b85ef8479d9902445898d3b394(D, _D_new_new_19688, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, G, finch_size(D, 0), finch_size(D, 1))
                __active_19671_size_19800 = glam_size(_active_19671, 0)
                __active_19671_size_19801 = glam_size(_active_19671, 1)
                _D_stored_19802 = glam_dimension_size(D, 0)
                _D_stored_19803 = glam_dimension_size(D, 1)
                __D_new_new_19688_stored_19804 = glam_nnz(_D_new_new_19688, __D_new_new_19688_nnz_count_19817, 0)
                __D_new_new_19688_stored_19805 = glam_nnz(_D_new_new_19688, __D_new_new_19688_nnz_count_19817, 1)
                __active_19671_est_19806 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19671_use_dense_19799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_dcb58bdb15f84fa69f6d4b6a1b863562(_D_stored_19802, _D_stored_19803, __D_new_new_19688_stored_19804, __D_new_new_19688_stored_19805, __active_19671_size_19800, __active_19671_size_19801, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __active_19671_est_19806, __active_19671_use_dense_19799)
                __D_new_new_19688_stored_19804 = glam_release!(__D_new_new_19688_stored_19804, glam_args)
                __D_new_new_19688_stored_19805 = glam_release!(__D_new_new_19688_stored_19805, glam_args)
                __active_19671_est_19806 = glam_release!(__active_19671_est_19806, glam_args)
                __active_19671_size_19800 = glam_release!(__active_19671_size_19800, glam_args)
                __active_19671_size_19801 = glam_release!(__active_19671_size_19801, glam_args)
                _D_stored_19802 = glam_release!(_D_stored_19802, glam_args)
                _D_stored_19803 = glam_release!(_D_stored_19803, glam_args)
                if __active_19671_use_dense_19799[]
                    __active_19671_nnz_count_19798 = glam_release!(__active_19671_nnz_count_19798, glam_args)
                    _active_19671 = glam_release!(_active_19671, glam_args)
                    _active_19671 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_19688, 0), finch_size(_D_new_new_19688, 1), ))
                    __active_19671_nnz_count_19798 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __active_19671_nnz_count_19798, ) = kernel_de8517d45fc4462686eb5de4c7a37e8e(_D_new_new_19688, _D_prev_19670, D, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _G_stored_19824, _G_stored_19837, G, _active_19671, __active_19671_nnz_count_19798, finch_size(_D_new_new_19688, 0), finch_size(_D_new_new_19688, 1))
                    __active_19671_use_dense_19799 = glam_release!(__active_19671_use_dense_19799, glam_args)
                    __active_19671_stored_19807 = glam_nnz(_active_19671, __active_19671_nnz_count_19798, 0)
                    __active_19671_stored_19808 = glam_nnz(_active_19671, __active_19671_nnz_count_19798, 1)
                    __active_19671_size_19809 = glam_size(_active_19671, 0)
                    __active_19671_size_19810 = glam_size(_active_19671, 1)
                    __active_19671_use_dense_19799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_19671_to_sparse_19811 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_to_sparse_19811, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_a42d443f2fb14da2b82aa4bf377e36e8(__active_19671_stored_19807, __active_19671_stored_19808, __active_19671_size_19809, __active_19671_size_19810, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __active_19671_use_dense_19799, __active_19671_to_sparse_19811)
                    __active_19671_size_19809 = glam_release!(__active_19671_size_19809, glam_args)
                    __active_19671_size_19810 = glam_release!(__active_19671_size_19810, glam_args)
                    __active_19671_stored_19807 = glam_release!(__active_19671_stored_19807, glam_args)
                    __active_19671_stored_19808 = glam_release!(__active_19671_stored_19808, glam_args)
                    if __active_19671_to_sparse_19811[]
                        __active_19671_to_sparse_19811 = glam_release!(__active_19671_to_sparse_19811, glam_args)
                        __active_19671_alt_19794 = glam_release!(__active_19671_alt_19794, glam_args)
                        __active_19671_alt_19794 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19671, 0), finch_size(_active_19671, 1), ))
                        (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_692acdb9f1fc43e7b4de60f650b9a2a7(_active_19671, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, D, G, __active_19671_alt_19794, finch_size(_active_19671, 0), finch_size(_active_19671, 1))
                    else
                        __active_19671_to_sparse_19811 = glam_release!(__active_19671_to_sparse_19811, glam_args)
                    end
                else
                    __active_19671_alt_19794 = glam_release!(__active_19671_alt_19794, glam_args)
                    __active_19671_alt_19794 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19688, 0), finch_size(_D_new_new_19688, 1), ))
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_a802237e6897428c9b94325dc08c0184(_D_new_new_19688, _D_prev_19670, D, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_use_dense_19799, _G_stored_19824, _G_stored_19837, _active_19671, G, __active_19671_alt_19794, finch_size(_D_new_new_19688, 0), finch_size(_D_new_new_19688, 1))
                end
            else
                (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_0bbde16193034c2bbacc61570435e957(D, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, G, finch_size(D, 0), finch_size(D, 1))
                __active_19671_size_19800 = glam_size(_active_19671, 0)
                __active_19671_size_19801 = glam_size(_active_19671, 1)
                _D_stored_19802 = glam_dimension_size(D, 0)
                _D_stored_19803 = glam_dimension_size(D, 1)
                __D_new_new_19688_stored_19804 = glam_dimension_size(__D_new_new_19688_alt_19813, 0)
                __D_new_new_19688_stored_19805 = glam_dimension_size(__D_new_new_19688_alt_19813, 1)
                __active_19671_est_19806 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19671_use_dense_19799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_dcb58bdb15f84fa69f6d4b6a1b863562(_D_stored_19802, _D_stored_19803, __D_new_new_19688_stored_19804, __D_new_new_19688_stored_19805, __active_19671_size_19800, __active_19671_size_19801, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __active_19671_est_19806, __active_19671_use_dense_19799)
                __D_new_new_19688_stored_19804 = glam_release!(__D_new_new_19688_stored_19804, glam_args)
                __D_new_new_19688_stored_19805 = glam_release!(__D_new_new_19688_stored_19805, glam_args)
                __active_19671_est_19806 = glam_release!(__active_19671_est_19806, glam_args)
                __active_19671_size_19800 = glam_release!(__active_19671_size_19800, glam_args)
                __active_19671_size_19801 = glam_release!(__active_19671_size_19801, glam_args)
                _D_stored_19802 = glam_release!(_D_stored_19802, glam_args)
                _D_stored_19803 = glam_release!(_D_stored_19803, glam_args)
                if __active_19671_use_dense_19799[]
                    __active_19671_nnz_count_19798 = glam_release!(__active_19671_nnz_count_19798, glam_args)
                    _active_19671 = glam_release!(_active_19671, glam_args)
                    _active_19671 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_19688_alt_19813, 0), finch_size(__D_new_new_19688_alt_19813, 1), ))
                    __active_19671_nnz_count_19798 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __active_19671_nnz_count_19798, ) = kernel_7253bdddb54048ceb1f836d7d176c15b(__D_new_new_19688_alt_19813, _D_prev_19670, D, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _G_stored_19824, _G_stored_19837, G, _active_19671, __active_19671_nnz_count_19798, finch_size(__D_new_new_19688_alt_19813, 0), finch_size(__D_new_new_19688_alt_19813, 1))
                    __active_19671_use_dense_19799 = glam_release!(__active_19671_use_dense_19799, glam_args)
                    __active_19671_stored_19807 = glam_nnz(_active_19671, __active_19671_nnz_count_19798, 0)
                    __active_19671_stored_19808 = glam_nnz(_active_19671, __active_19671_nnz_count_19798, 1)
                    __active_19671_size_19809 = glam_size(_active_19671, 0)
                    __active_19671_size_19810 = glam_size(_active_19671, 1)
                    __active_19671_use_dense_19799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_19671_to_sparse_19811 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_to_sparse_19811, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_a42d443f2fb14da2b82aa4bf377e36e8(__active_19671_stored_19807, __active_19671_stored_19808, __active_19671_size_19809, __active_19671_size_19810, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __active_19671_use_dense_19799, __active_19671_to_sparse_19811)
                    __active_19671_size_19809 = glam_release!(__active_19671_size_19809, glam_args)
                    __active_19671_size_19810 = glam_release!(__active_19671_size_19810, glam_args)
                    __active_19671_stored_19807 = glam_release!(__active_19671_stored_19807, glam_args)
                    __active_19671_stored_19808 = glam_release!(__active_19671_stored_19808, glam_args)
                    if __active_19671_to_sparse_19811[]
                        __active_19671_to_sparse_19811 = glam_release!(__active_19671_to_sparse_19811, glam_args)
                        __active_19671_alt_19794 = glam_release!(__active_19671_alt_19794, glam_args)
                        __active_19671_alt_19794 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19671, 0), finch_size(_active_19671, 1), ))
                        (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_692acdb9f1fc43e7b4de60f650b9a2a7(_active_19671, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, D, G, __active_19671_alt_19794, finch_size(_active_19671, 0), finch_size(_active_19671, 1))
                    else
                        __active_19671_to_sparse_19811 = glam_release!(__active_19671_to_sparse_19811, glam_args)
                    end
                else
                    __active_19671_alt_19794 = glam_release!(__active_19671_alt_19794, glam_args)
                    __active_19671_alt_19794 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_19688_alt_19813, 0), finch_size(__D_new_new_19688_alt_19813, 1), ))
                    (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_1b00fc04b0f043c3993ed6ab9b7a1ba5(__D_new_new_19688_alt_19813, _D_prev_19670, D, __D_new_new_19688_in_dense_19816, __active_19671_use_dense_19799, _D_new_new_19688, _G_stored_19824, _G_stored_19837, _active_19671, G, __active_19671_alt_19794, finch_size(__D_new_new_19688_alt_19813, 0), finch_size(__D_new_new_19688_alt_19813, 1))
                end
            end
            __active_19671_in_dense_19797 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_in_dense_19797, __active_19671_use_dense_19799, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, ) = kernel_3b205be9dd364bb5bd2bd336bff0a1a0(__active_19671_use_dense_19799, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, D, G, __active_19671_in_dense_19797)
            if __active_19671_use_dense_19799[]
                __active_19671_use_dense_19799 = glam_release!(__active_19671_use_dense_19799, glam_args)
                _changed_19689 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_in_dense_19797, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, _changed_19689, D, G, ) = kernel_8d08c694c0104c5dbcd814814ddf9b8e(_active_19671, D, _D_prev_19670, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_in_dense_19797, _D_new_new_19688, _G_stored_19824, _G_stored_19837, G, _changed_19689, finch_size(_active_19671, 0), finch_size(_active_19671, 1))
            else
                __active_19671_use_dense_19799 = glam_release!(__active_19671_use_dense_19799, glam_args)
                _changed_19689 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_alt_19794, __active_19671_in_dense_19797, _D_new_new_19688, _D_prev_19670, _G_stored_19824, _G_stored_19837, _active_19671, _changed_19689, D, G, ) = kernel_c23779d152ab44d0bcdd8b5096ca5642(__active_19671_alt_19794, D, _D_prev_19670, __D_new_new_19688_alt_19813, __D_new_new_19688_in_dense_19816, __active_19671_in_dense_19797, _D_new_new_19688, _G_stored_19824, _G_stored_19837, _active_19671, G, _changed_19689, finch_size(__active_19671_alt_19794, 0), finch_size(__active_19671_alt_19794, 1))
            end
        end
        _changed_19689 = glam_release!(_changed_19689, glam_args)
        __active_19671_in_alt_19812 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19688_in_dense_19816, __active_19671_in_alt_19812, D, ) = kernel_affd606e2e804a06acfc52352f95c882(__active_19671_in_dense_19797, __D_new_new_19688_in_dense_19816, D, __active_19671_in_alt_19812)
        __D_new_new_19688_alt_19813 = glam_release!(__D_new_new_19688_alt_19813, glam_args)
        __D_new_new_19688_nnz_count_19817 = glam_release!(__D_new_new_19688_nnz_count_19817, glam_args)
        __active_19671_alt_19794 = glam_release!(__active_19671_alt_19794, glam_args)
        __active_19671_in_dense_19797 = glam_release!(__active_19671_in_dense_19797, glam_args)
        __active_19671_nnz_count_19798 = glam_release!(__active_19671_nnz_count_19798, glam_args)
        _D_new_new_19688 = glam_release!(_D_new_new_19688, glam_args)
        _D_prev_19670 = glam_release!(_D_prev_19670, glam_args)
        _G_stored_19824 = glam_release!(_G_stored_19824, glam_args)
        _G_stored_19837 = glam_release!(_G_stored_19837, glam_args)
        _active_19671 = glam_release!(_active_19671, glam_args)
        if __active_19671_in_alt_19812[]
            __active_19671_in_alt_19812 = glam_release!(__active_19671_in_alt_19812, glam_args)
        else
            __active_19671_in_alt_19812 = glam_release!(__active_19671_in_alt_19812, glam_args)
        end
        __D_new_new_19688_in_alt_19844 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_19688_in_alt_19844, D, ) = kernel_cca7cb8c31af4bcf8ebc29339ab8da51(__D_new_new_19688_in_dense_19816, D, __D_new_new_19688_in_alt_19844)
        __D_new_new_19688_in_dense_19816 = glam_release!(__D_new_new_19688_in_dense_19816, glam_args)
        if __D_new_new_19688_in_alt_19844[]
            __D_new_new_19688_in_alt_19844 = glam_release!(__D_new_new_19688_in_alt_19844, glam_args)
        else
            __D_new_new_19688_in_alt_19844 = glam_release!(__D_new_new_19688_in_alt_19844, glam_args)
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
