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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13781 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13782 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13782, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{true, Bool}(true)
        v5 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_ca3dd9eea0a543e0a2301cb03b1dc3cb_scalars(v0,v1,v2,v3,v4,v5,v7,v8)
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

function kernel_ca3dd9eea0a543e0a2301cb03b1dc3cb(v0, v1, v2, v3, v4, v5, v7, v8)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_ca3dd9eea0a543e0a2301cb03b1dc3cb_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: #delta#13753, #start#13754, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = 1
    Finch.@finch_kernel function kernel_ebf37e938fcd46cabf04d2327e43b8f3_scalars(v0,v1,v2,v3,v4)
        v2[] := 2.0
        v3 .= Inf
        for v7 = 1:v4
            v3[] <<min>>= v0[v7]
        end
        return v2,v3,v0,v1
    end
end)

function kernel_ebf37e938fcd46cabf04d2327e43b8f3(v0, v1, v2, v3, v4)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_results = kernel_ebf37e938fcd46cabf04d2327e43b8f3_scalars(v0, v1, glam_s_v2, glam_s_v3, v4)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13755 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13756 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13763 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13780 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13755, #condition#13780, #delta#13753, #init_arg#13756, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_d3ff5f7ac2cc46c0870fabd6e1a47f65_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

function kernel_d3ff5f7ac2cc46c0870fabd6e1a47f65(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{true, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_d3ff5f7ac2cc46c0870fabd6e1a47f65_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #D_bucket#13755 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13768 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13765 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13770 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13755, #D_reached#13768, #bucket#13764, #condition#13770, #delta#13753, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_1e460ca01c0547929d2a5a4088e157e2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

function kernel_1e460ca01c0547929d2a5a4088e157e2(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_1e460ca01c0547929d2a5a4088e157e2_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13792 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13784_in_dense#13808 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13784_nnz_count#13809 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_in_dense#13808, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #changed#13792, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G, ##active#13784_nnz_count#13809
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
    Finch.@finch_kernel function kernel_e7fc3b4947cd4661bd7461a136efd2d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_e7fc3b4947cd4661bd7461a136efd2d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_e7fc3b4947cd4661bd7461a136efd2d6_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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
# arguments: ##active#13784_stored#13824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13825 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_size#13823 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_est#13827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_use_dense#13822 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_use_dense#13822, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_5258305bbf674b668de645f1c94c28bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_5258305bbf674b668de645f1c94c28bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_5258305bbf674b668de645f1c94c28bf_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_nnz_count#13821 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13768_new#13791_alt#13818, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G, ###D_reached#13768_new#13791_nnz_count#13821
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
    Finch.@finch_kernel function kernel_2cd4b60c06bb4ab59a41155b740947b2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_2cd4b60c06bb4ab59a41155b740947b2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_2cd4b60c06bb4ab59a41155b740947b2_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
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
# arguments: ###D_reached#13768_new#13791_stored#13828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_size#13829 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_use_dense#13822 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13768_new#13791_to_sparse#13830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_to_sparse#13830, ###D_reached#13768_new#13791_use_dense#13822, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_7435294bd1ed4f6c9cdfd8c48232c419_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * v1[]))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_7435294bd1ed4f6c9cdfd8c48232c419(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_7435294bd1ed4f6c9cdfd8c48232c419_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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
# arguments: ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_use_dense#13822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_use_dense#13822, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_3e165ef642084a39ab8020963e11cb7d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_3e165ef642084a39ab8020963e11cb7d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_3e165ef642084a39ab8020963e11cb7d_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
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
# arguments: #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_use_dense#13822 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_use_dense#13822, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_9b3a6cb7384c4784a90e39ce4912d625_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_9b3a6cb7384c4784a90e39ce4912d625(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_9b3a6cb7384c4784a90e39ce4912d625_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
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
# arguments: ###D_reached#13768_new#13791_use_dense#13822 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_6ea6621f7c86495b872e26f0f3f6e1d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_6ea6621f7c86495b872e26f0f3f6e1d3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_6ea6621f7c86495b872e26f0f3f6e1d3_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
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
# arguments: ###active#13784_alt#13806_stored#13833 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13834 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_size#13832 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_est#13836 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_use_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_use_dense#13831, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_4df083cf10a545eaa03d79dfe5eb5649_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_4df083cf10a545eaa03d79dfe5eb5649(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_4df083cf10a545eaa03d79dfe5eb5649_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_nnz_count#13821 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13768_new#13791_alt#13818, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G, ###D_reached#13768_new#13791_nnz_count#13821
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
    Finch.@finch_kernel function kernel_3e3396aae6234cf88d2468b57b6d5412_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_3e3396aae6234cf88d2468b57b6d5412(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_3e3396aae6234cf88d2468b57b6d5412_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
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
# arguments: ###D_reached#13768_new#13791_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_size#13838 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_use_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13768_new#13791_to_sparse#13839 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_to_sparse#13839, ###D_reached#13768_new#13791_use_dense#13831, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
# reuses kernel_7435294bd1ed4f6c9cdfd8c48232c419

# block kernel 14
# arguments: ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_use_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_use_dense#13831, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
# reuses kernel_3e165ef642084a39ab8020963e11cb7d

# block kernel 15
# arguments: ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_use_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_use_dense#13831, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_ee937f6117ec48c08811841896e2131a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_ee937f6117ec48c08811841896e2131a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_ee937f6117ec48c08811841896e2131a_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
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
# arguments: ###D_reached#13768_new#13791_use_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
# reuses kernel_6ea6621f7c86495b872e26f0f3f6e1d3

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_0231baa92ac446138087b350e6a79bd0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_0231baa92ac446138087b350e6a79bd0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_0231baa92ac446138087b350e6a79bd0_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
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
# arguments: ###D_reached#13768_new#13791_stored#13812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13784_size#13811 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_est#13813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_b67ffe5b28784e4ab6c802976bbe0bfa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_b67ffe5b28784e4ab6c802976bbe0bfa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_b67ffe5b28784e4ab6c802976bbe0bfa_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_nnz_count#13809 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G, ##active#13784_nnz_count#13809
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
    Finch.@finch_kernel function kernel_7253db40ed6641349baadce49dcb3b54_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_7253db40ed6641349baadce49dcb3b54(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_7253db40ed6641349baadce49dcb3b54_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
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
# arguments: ##active#13784_stored#13814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13784_size#13815 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13784_to_sparse#13816 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_to_sparse#13816, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_c90278c601994f05aa485aeb90117207_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v18,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_c90278c601994f05aa485aeb90117207(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_c90278c601994f05aa485aeb90117207_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_e06453efa46f4972a385b1754c987b1b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_e06453efa46f4972a385b1754c987b1b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_e06453efa46f4972a385b1754c987b1b_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16)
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
# arguments: ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_73af8527231544fe866b690be5078a7d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_73af8527231544fe866b690be5078a7d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_73af8527231544fe866b690be5078a7d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_0c6a3cebf9364dd2ae20bf2292f469fe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_0c6a3cebf9364dd2ae20bf2292f469fe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_0c6a3cebf9364dd2ae20bf2292f469fe_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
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
# arguments: ###D_reached#13768_new#13791_stored#13812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13784_size#13811 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_est#13813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
# reuses kernel_b67ffe5b28784e4ab6c802976bbe0bfa

# block kernel 25
# arguments: ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_nnz_count#13809 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G, ##active#13784_nnz_count#13809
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
    Finch.@finch_kernel function kernel_533a7cfe76654b6a93d405f3cc559d37_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_533a7cfe76654b6a93d405f3cc559d37(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_533a7cfe76654b6a93d405f3cc559d37_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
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
# arguments: ##active#13784_stored#13814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13784_size#13815 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13784_to_sparse#13816 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_to_sparse#13816, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
# reuses kernel_c90278c601994f05aa485aeb90117207

# block kernel 27
# arguments: #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
# reuses kernel_e06453efa46f4972a385b1754c987b1b

# block kernel 28
# arguments: ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_0c877e3a5276448cb10219e94eaf0a02_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_0c877e3a5276448cb10219e94eaf0a02(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_0c877e3a5276448cb10219e94eaf0a02_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: ##active#13784_use_dense#13810 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_in_dense#13808 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_in_dense#13808, ##active#13784_use_dense#13810, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_fec8fe2301ef421bbb6454ddab15ccc6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_fec8fe2301ef421bbb6454ddab15ccc6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_fec8fe2301ef421bbb6454ddab15ccc6_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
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
# arguments: #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13784_in_dense#13808 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_in_dense#13808, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #changed#13792, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_25bd985101db4d6ea3b2a3ff90aaab0b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_25bd985101db4d6ea3b2a3ff90aaab0b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_25bd985101db4d6ea3b2a3ff90aaab0b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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
# arguments: ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13755_prev#13783 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_in_dense#13808 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13784 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_bucket#13755_prev#13783, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_in_dense#13808, #G_stored#13826, #G_stored#13835, #active#13784, #bucket#13764, #changed#13792, #delta#13753, #hi#13767, #lo#13766, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_735b209a763b490d923c750b830d88dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_735b209a763b490d923c750b830d88dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_735b209a763b490d923c750b830d88dc_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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
# arguments: ##active#13784_in_dense#13808 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13784_in_alt#13817 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_dense#13820, ##D_reached#13768_new#13791, ##active#13784_alt#13806, ##active#13784_in_alt#13817, #G_stored#13826, #G_stored#13835, #bucket#13764, #delta#13753, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_92dbe658d31f4e3d9508ea728f246fc6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_92dbe658d31f4e3d9508ea728f246fc6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_92dbe658d31f4e3d9508ea728f246fc6_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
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
# arguments: ###D_reached#13768_new#13791_in_dense#13820 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13768_new#13791_in_alt#13840 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ###D_reached#13768_new#13791_in_alt#13840, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #bucket#13764, #delta#13753, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_5585f2cf12224ad18524b8ddb13948c2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_5585f2cf12224ad18524b8ddb13948c2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_5585f2cf12224ad18524b8ddb13948c2_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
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
# arguments: ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13768_new#13791_nnz_count#13821 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13768_new#13791_alt#13818, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #bucket#13764, #delta#13753, #start#13754, D, G, ###D_reached#13768_new#13791_nnz_count#13821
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
    Finch.@finch_kernel function kernel_a40b588bbec94328b12dc2f6c515e230_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_a40b588bbec94328b12dc2f6c515e230(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_a40b588bbec94328b12dc2f6c515e230_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 35
# arguments: #bucket#13764 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13768_new#13791_alt#13818 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13768_new#13791 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13784_alt#13806 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13765 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13770 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13768_new#13791_alt#13818, ##D_reached#13768_new#13791, ##active#13784_alt#13806, #G_stored#13826, #G_stored#13835, #bucket#13764, #condition#13770, #delta#13753, #start#13754, D, G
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
    Finch.@finch_kernel function kernel_4bcf1c8bd229428c831f785b20d50200_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_4bcf1c8bd229428c831f785b20d50200(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_4bcf1c8bd229428c831f785b20d50200_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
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
# arguments: #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13755 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13756 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_bucket#13755, #G_H#13760, #G_L#13757, #delta#13753, #init_arg#13756, #start#13754, D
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
    Finch.@finch_kernel function kernel_277db1dbf3ff40878ecda17f087bfb33_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

function kernel_277db1dbf3ff40878ecda17f087bfb33(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_results = kernel_277db1dbf3ff40878ecda17f087bfb33_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: #D_bucket#13755 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13775 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13772 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13755, #D_reached#13775, #G_H#13760, #G_L#13757, #bucket#13771, #condition#13779, #delta#13753, #start#13754, D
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
    Finch.@finch_kernel function kernel_0a729213aabd449b897b3832054331e0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

function kernel_0a729213aabd449b897b3832054331e0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_0a729213aabd449b897b3832054331e0_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 38
# arguments: #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13797 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13786_in_dense#13843 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13786_nnz_count#13844 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_in_dense#13843, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #changed#13797, #delta#13753, #hi#13774, #lo#13773, #start#13754, D, ##active#13786_nnz_count#13844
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
    Finch.@finch_kernel function kernel_5346f108553e4892b10a169ef4e7d9b5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_5346f108553e4892b10a169ef4e7d9b5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_5346f108553e4892b10a169ef4e7d9b5_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19)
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
# arguments: ##active#13786_stored#13859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_size#13860 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_size#13858 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_est#13862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_use_dense#13857 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_use_dense#13857, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_482990bb96f94029bd720e03c4eb3119_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v19[] := (v18[] > (0.04 * v3[]))
        return v4,v19,v5,v6,v2,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_482990bb96f94029bd720e03c4eb3119(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_482990bb96f94029bd720e03c4eb3119_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_nnz_count#13856 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13775_new#13796_alt#13853, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D, ###D_reached#13775_new#13796_nnz_count#13856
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
    Finch.@finch_kernel function kernel_25660af7650f46709e392c89f624f519_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_25660af7650f46709e392c89f624f519(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_25660af7650f46709e392c89f624f519_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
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
# arguments: ###D_reached#13775_new#13796_stored#13863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_size#13864 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_use_dense#13857 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13775_new#13796_to_sparse#13865 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_to_sparse#13865, ###D_reached#13775_new#13796_use_dense#13857, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_bc3695328af040efa59653f84e8b0143_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v18,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_bc3695328af040efa59653f84e8b0143(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_bc3695328af040efa59653f84e8b0143_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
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
# arguments: ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_use_dense#13857 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_use_dense#13857, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_db10c8deca584280aa1e4156fd2519d4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_db10c8deca584280aa1e4156fd2519d4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_db10c8deca584280aa1e4156fd2519d4_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# arguments: #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13775_new#13796_use_dense#13857 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_use_dense#13857, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_1dd6805bbaf94968a6a0708686afbdf6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_1dd6805bbaf94968a6a0708686afbdf6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_1dd6805bbaf94968a6a0708686afbdf6_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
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
# arguments: ###D_reached#13775_new#13796_use_dense#13857 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_23b3245b83c04aa59d687a9338f5e9d4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_23b3245b83c04aa59d687a9338f5e9d4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_23b3245b83c04aa59d687a9338f5e9d4_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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
# arguments: ###active#13786_alt#13841_stored#13868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_size#13869 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_size#13867 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_est#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_use_dense#13866 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_use_dense#13866, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_b027cb80e57144d3b48fcdc7a7eaee23_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v19[] := (v18[] > (0.04 * v3[]))
        return v4,v19,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_b027cb80e57144d3b48fcdc7a7eaee23(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_b027cb80e57144d3b48fcdc7a7eaee23_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_nnz_count#13856 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13775_new#13796_alt#13853, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D, ###D_reached#13775_new#13796_nnz_count#13856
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
    Finch.@finch_kernel function kernel_8b90b05cffeb427e9ee124bb09320a38_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_8b90b05cffeb427e9ee124bb09320a38(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_8b90b05cffeb427e9ee124bb09320a38_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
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
# arguments: ###D_reached#13775_new#13796_stored#13872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_size#13873 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_use_dense#13866 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13775_new#13796_to_sparse#13874 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_to_sparse#13874, ###D_reached#13775_new#13796_use_dense#13866, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
# reuses kernel_bc3695328af040efa59653f84e8b0143

# block kernel 48
# arguments: ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_use_dense#13866 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_use_dense#13866, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
# reuses kernel_db10c8deca584280aa1e4156fd2519d4

# block kernel 49
# arguments: ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13775_new#13796_use_dense#13866 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_use_dense#13866, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_757f569685c245ee8317b9b622dc1fbd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_757f569685c245ee8317b9b622dc1fbd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_757f569685c245ee8317b9b622dc1fbd_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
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
# arguments: ###D_reached#13775_new#13796_use_dense#13866 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
# reuses kernel_23b3245b83c04aa59d687a9338f5e9d4

# block kernel 51
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_9eb71381bb5a41bca1cb37e2cde27a43_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_9eb71381bb5a41bca1cb37e2cde27a43(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_9eb71381bb5a41bca1cb37e2cde27a43_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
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
# arguments: ###D_reached#13775_new#13796_stored#13847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_size#13846 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_est#13848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_593fee1ef4d34be498f6db3698f080d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_593fee1ef4d34be498f6db3698f080d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_593fee1ef4d34be498f6db3698f080d7_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_nnz_count#13844 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D, ##active#13786_nnz_count#13844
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
    Finch.@finch_kernel function kernel_457f4a8df66f4133945e3de4aa260c72_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_457f4a8df66f4133945e3de4aa260c72(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_457f4a8df66f4133945e3de4aa260c72_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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
# arguments: ##active#13786_stored#13849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_size#13850 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13786_to_sparse#13851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_to_sparse#13851, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_e6f3575e75d84e92b7cb507e7bbc78fe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v19,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_e6f3575e75d84e92b7cb507e7bbc78fe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_e6f3575e75d84e92b7cb507e7bbc78fe_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
# arguments: #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_02f932ba494347d8ad80772bb5195622_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_02f932ba494347d8ad80772bb5195622(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_02f932ba494347d8ad80772bb5195622_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17)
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
# arguments: ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_1c6a726f144b44ffbf61a126b4cfabe0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_1c6a726f144b44ffbf61a126b4cfabe0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_1c6a726f144b44ffbf61a126b4cfabe0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_39e4cd4f2ef041f6baf7666cb1b3d1b1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_39e4cd4f2ef041f6baf7666cb1b3d1b1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_39e4cd4f2ef041f6baf7666cb1b3d1b1_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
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
# arguments: ###D_reached#13775_new#13796_stored#13847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_size#13846 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_est#13848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
# reuses kernel_593fee1ef4d34be498f6db3698f080d7

# block kernel 59
# arguments: ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_nnz_count#13844 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D, ##active#13786_nnz_count#13844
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
    Finch.@finch_kernel function kernel_0207b81e8a344f3cb78ae7455392b17e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_0207b81e8a344f3cb78ae7455392b17e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_0207b81e8a344f3cb78ae7455392b17e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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
# arguments: ##active#13786_stored#13849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_size#13850 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13786_to_sparse#13851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_to_sparse#13851, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
# reuses kernel_e6f3575e75d84e92b7cb507e7bbc78fe

# block kernel 61
# arguments: #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
# reuses kernel_02f932ba494347d8ad80772bb5195622

# block kernel 62
# arguments: ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_ab05036e462f4afd8a0ac250dc3e44e1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_ab05036e462f4afd8a0ac250dc3e44e1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_ab05036e462f4afd8a0ac250dc3e44e1_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# arguments: ##active#13786_use_dense#13845 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_in_dense#13843 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_in_dense#13843, ##active#13786_use_dense#13845, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_12400ee0242142acb7d572892376de93_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_12400ee0242142acb7d572892376de93(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_12400ee0242142acb7d572892376de93_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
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
# arguments: #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13786_in_dense#13843 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_in_dense#13843, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #changed#13797, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_024b56f0b24e4cbca145d2bc665787af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_024b56f0b24e4cbca145d2bc665787af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_024b56f0b24e4cbca145d2bc665787af_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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
# arguments: ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13755_prev#13785 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_in_dense#13843 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13786 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13797 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_bucket#13755_prev#13785, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_in_dense#13843, #G_H#13760, #G_L#13757, #active#13786, #bucket#13771, #changed#13797, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_d6ad41e209f94c8ea56965bc6231faaa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_d6ad41e209f94c8ea56965bc6231faaa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_d6ad41e209f94c8ea56965bc6231faaa_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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
# arguments: ##active#13786_in_dense#13843 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13786_in_alt#13852 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_dense#13855, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, ##active#13786_in_alt#13852, #G_H#13760, #G_L#13757, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_e45ca607ee3e4cb1ba8dc68367c3a963_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_e45ca607ee3e4cb1ba8dc68367c3a963(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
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
    glam_results = kernel_e45ca607ee3e4cb1ba8dc68367c3a963_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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
# arguments: ###D_reached#13775_new#13796_in_dense#13855 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_in_alt#13875 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ###D_reached#13775_new#13796_in_alt#13875, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D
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
    Finch.@finch_kernel function kernel_5164d167c53449da8eb9a3a2fd4a5de9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_5164d167c53449da8eb9a3a2fd4a5de9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_5164d167c53449da8eb9a3a2fd4a5de9_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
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
# arguments: ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13775_new#13796_nnz_count#13856 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13775_new#13796_alt#13853, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #bucket#13771, #delta#13753, #hi#13774, #lo#13773, #start#13754, D, ###D_reached#13775_new#13796_nnz_count#13856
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
    Finch.@finch_kernel function kernel_e41308e445fc462abb544ee35ae376ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

function kernel_e41308e445fc462abb544ee35ae376ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_e41308e445fc462abb544ee35ae376ee_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13773 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13774 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13760 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13771 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13754 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13775_new#13796_alt#13853 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13775_new#13796 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13757_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13757_stored#13870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13786_alt#13841 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13757 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13755 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13777 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13772 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13775_new#13796_alt#13853, ##D_reached#13775_new#13796, ##G_L#13757_stored#13861, ##G_L#13757_stored#13870, ##active#13786_alt#13841, #G_H#13760, #G_L#13757, #bucket#13771, #condition#13779, #delta#13753, #start#13754, D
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
    Finch.@finch_kernel function kernel_a254a5a1b5d14e9690608c6f05292aa2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_a254a5a1b5d14e9690608c6f05292aa2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a254a5a1b5d14e9690608c6f05292aa2_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13790_nnz_count#13879 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#13789, #active#13790, D, D_new, G, ##active#13790_nnz_count#13879
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = 1
    Finch.@finch_kernel function kernel_edf9d0e9b3f8404492642cd21a6c5e79_scalars(v0,v1,v2,v3,v4,v5,v6)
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

function kernel_edf9d0e9b3f8404492642cd21a6c5e79(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_edf9d0e9b3f8404492642cd21a6c5e79_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 71
# arguments: #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#13801, #D_prev#13789, #active#13790, #changed#13802, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_86e6fe7ad7ee45f3a4a08445d1b667d5_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_86e6fe7ad7ee45f3a4a08445d1b667d5(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_86e6fe7ad7ee45f3a4a08445d1b667d5_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 72
# arguments: ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13802 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_in_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13790_alt#13876, ##active#13790_in_dense#13878, #D_new_new#13801, #D_prev#13789, #active#13790, #changed#13802, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d2c76ddcf8324ac081bf2b3228be99f0_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_d2c76ddcf8324ac081bf2b3228be99f0(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_d2c76ddcf8324ac081bf2b3228be99f0_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 73
# arguments: ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_in_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13802 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_in_dense#13878, #D_new_new#13801, #D_prev#13789, #active#13790, #changed#13802, D, G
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
    Finch.@finch_kernel function kernel_8aad0db6d6e14f369daffca1790a3da7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_8aad0db6d6e14f369daffca1790a3da7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_8aad0db6d6e14f369daffca1790a3da7_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 74
# arguments: ##active#13790_stored#13895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13896 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13801_size#13894 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_est#13898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13801_use_dense#13893 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_use_dense#13893, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_ee257467625545c09aaf805da9997e0a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

function kernel_ee257467625545c09aaf805da9997e0a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_ee257467625545c09aaf805da9997e0a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_nnz_count#13892 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13801_alt#13889, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G, ##D_new_new#13801_nnz_count#13892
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
    Finch.@finch_kernel function kernel_a9ee00f0ed764244a05dcfbe676c05a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_a9ee00f0ed764244a05dcfbe676c05a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_a9ee00f0ed764244a05dcfbe676c05a5_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 76
# arguments: ##D_new_new#13801_stored#13899 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13801_size#13900 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_use_dense#13893 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13801_to_sparse#13901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_to_sparse#13901, ##D_new_new#13801_use_dense#13893, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_c3d0a88b9289441d9dfba6ca37578464_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_c3d0a88b9289441d9dfba6ca37578464(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_c3d0a88b9289441d9dfba6ca37578464_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 77
# arguments: #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_use_dense#13893 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_use_dense#13893, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_741335dcd2a7490cad7a03a1ece4b773_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_741335dcd2a7490cad7a03a1ece4b773(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_741335dcd2a7490cad7a03a1ece4b773_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 78
# arguments: #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_use_dense#13893 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_use_dense#13893, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_8c3cb7b33fcc42b8b4564db8fe9d8500_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_8c3cb7b33fcc42b8b4564db8fe9d8500(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_8c3cb7b33fcc42b8b4564db8fe9d8500_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 79
# arguments: ##D_new_new#13801_use_dense#13893 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_7af954d5919a4c05aaf4756e340af4b2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_7af954d5919a4c05aaf4756e340af4b2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_7af954d5919a4c05aaf4756e340af4b2_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 80
# arguments: ###active#13790_alt#13876_stored#13904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13905 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13801_size#13903 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_est#13907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13801_use_dense#13902 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_use_dense#13902, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_7e03afcfa30647ffb8c95373d40f0aef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

function kernel_7e03afcfa30647ffb8c95373d40f0aef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_7e03afcfa30647ffb8c95373d40f0aef_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_nnz_count#13892 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13801_alt#13889, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G, ##D_new_new#13801_nnz_count#13892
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
    Finch.@finch_kernel function kernel_443380320959440badb672644a13979e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_443380320959440badb672644a13979e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_443380320959440badb672644a13979e_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 82
# arguments: ##D_new_new#13801_stored#13908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13801_size#13909 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_use_dense#13902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13801_to_sparse#13910 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_to_sparse#13910, ##D_new_new#13801_use_dense#13902, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
# reuses kernel_c3d0a88b9289441d9dfba6ca37578464

# block kernel 83
# arguments: #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_use_dense#13902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_use_dense#13902, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
# reuses kernel_741335dcd2a7490cad7a03a1ece4b773

# block kernel 84
# arguments: ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_use_dense#13902 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_use_dense#13902, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_b85990804f234b5cb79f49a9bfcba137_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_b85990804f234b5cb79f49a9bfcba137(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_b85990804f234b5cb79f49a9bfcba137_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 85
# arguments: ##D_new_new#13801_use_dense#13902 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
# reuses kernel_7af954d5919a4c05aaf4756e340af4b2

# block kernel 86
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_68b1f5ab62e449988c64f758cc970ea1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_68b1f5ab62e449988c64f758cc970ea1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_68b1f5ab62e449988c64f758cc970ea1_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 87
# arguments: #D_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13801_stored#13883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13790_size#13881 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_est#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_585ecb5d19b14841be3eb32ecf21852c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_585ecb5d19b14841be3eb32ecf21852c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_585ecb5d19b14841be3eb32ecf21852c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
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
# arguments: #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13790_nnz_count#13879 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G, ##active#13790_nnz_count#13879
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
    Finch.@finch_kernel function kernel_02c8b64b016f4e9aafc7f3effef3ff74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_02c8b64b016f4e9aafc7f3effef3ff74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_02c8b64b016f4e9aafc7f3effef3ff74_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 89
# arguments: ##active#13790_stored#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13790_size#13886 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_to_sparse#13887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_to_sparse#13887, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_ac37dce2c77048c8ad1a526c96454452_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_ac37dce2c77048c8ad1a526c96454452(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_ac37dce2c77048c8ad1a526c96454452_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_c05d8ab14dd248c3b8fb9e7c976d00bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_c05d8ab14dd248c3b8fb9e7c976d00bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_c05d8ab14dd248c3b8fb9e7c976d00bf_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 91
# arguments: #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_351d9843e1594943a0e567633ce49560_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_351d9843e1594943a0e567633ce49560(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_351d9843e1594943a0e567633ce49560_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_e0a45929105d42c3a1175fea6c9454e1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_e0a45929105d42c3a1175fea6c9454e1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_e0a45929105d42c3a1175fea6c9454e1_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: #D_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13801_stored#13883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13790_size#13881 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_est#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
# reuses kernel_585ecb5d19b14841be3eb32ecf21852c

# block kernel 94
# arguments: ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13790_nnz_count#13879 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G, ##active#13790_nnz_count#13879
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
    Finch.@finch_kernel function kernel_5cf13c1438854662aa09f68386a4d9d0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_5cf13c1438854662aa09f68386a4d9d0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5cf13c1438854662aa09f68386a4d9d0_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 95
# arguments: ##active#13790_stored#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13790_size#13886 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_to_sparse#13887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_to_sparse#13887, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
# reuses kernel_ac37dce2c77048c8ad1a526c96454452

# block kernel 96
# arguments: #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
# reuses kernel_c05d8ab14dd248c3b8fb9e7c976d00bf

# block kernel 97
# arguments: ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_186e0d1967c74b44b218af0aace625ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_186e0d1967c74b44b218af0aace625ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_186e0d1967c74b44b218af0aace625ff_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 98
# arguments: ##active#13790_use_dense#13880 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13790_in_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_in_dense#13878, ##active#13790_use_dense#13880, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, D, G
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
    Finch.@finch_kernel function kernel_a77856f88e874705a3d409a219406c49_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_a77856f88e874705a3d409a219406c49(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_a77856f88e874705a3d409a219406c49_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13790_in_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_in_dense#13878, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, #changed#13802, D, G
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
    Finch.@finch_kernel function kernel_9d9b64fde6cb4bd5a15596883bfc5705_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_9d9b64fde6cb4bd5a15596883bfc5705(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_9d9b64fde6cb4bd5a15596883bfc5705_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 100
# arguments: ##active#13790_alt#13876 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13789 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_alt#13889 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13790_in_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13801 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13790 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_alt#13889, ##D_new_new#13801_in_dense#13891, ##active#13790_alt#13876, ##active#13790_in_dense#13878, #D_new_new#13801, #D_prev#13789, #G_stored#13897, #G_stored#13906, #active#13790, #changed#13802, D, G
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
    Finch.@finch_kernel function kernel_ee55fdc514ba4668998d6fdc282c6b11_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_ee55fdc514ba4668998d6fdc282c6b11(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_ee55fdc514ba4668998d6fdc282c6b11_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 101
# arguments: ##active#13790_in_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13790_in_alt#13888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_in_dense#13891, ##active#13790_in_alt#13888, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_927b635ace0041b7aaa326461cd06942_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_927b635ace0041b7aaa326461cd06942(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_927b635ace0041b7aaa326461cd06942_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 102
# arguments: ##D_new_new#13801_in_dense#13891 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13801_in_alt#13911 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13801_in_alt#13911, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b8c54f2987a44f59bb8f85f029d197e2_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_b8c54f2987a44f59bb8f85f029d197e2(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_b8c54f2987a44f59bb8f85f029d197e2_scalars(glam_s_v0, v1, glam_s_v2)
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
    local nG0, D, D_new, _ok_13781, _condition_13782, _delta_13753, _start_13754, _init_arg_13756, _D_bucket_13755, _ok_13763, _condition_13780, _D_reached_13768, _bucket_13764, _remaining_13765, _condition_13770, _init_arg_13793, _active_13784, __active_13784_nnz_count_13809, _init_arg_13795, __D_reached_13768_new_13791, ___D_reached_13768_new_13791_nnz_count_13821, _init_arg_13807, __active_13784_alt_13806, _init_arg_13819, ___D_reached_13768_new_13791_alt_13818, _G_stored_13826, _G_stored_13835, _lo_13766, _hi_13767, __D_bucket_13755_prev_13783, _changed_13792, __active_13784_in_dense_13808, ___D_reached_13768_new_13791_in_dense_13820, ___D_reached_13768_new_13791_size_13823, __active_13784_stored_13824, _G_size_13825, ___D_reached_13768_new_13791_est_13827, ___D_reached_13768_new_13791_use_dense_13822, ___D_reached_13768_new_13791_stored_13828, ___D_reached_13768_new_13791_size_13829, ___D_reached_13768_new_13791_to_sparse_13830, ___D_reached_13768_new_13791_size_13832, ___active_13784_alt_13806_stored_13833, _G_size_13834, ___D_reached_13768_new_13791_est_13836, ___D_reached_13768_new_13791_use_dense_13831, ___D_reached_13768_new_13791_stored_13837, ___D_reached_13768_new_13791_size_13838, ___D_reached_13768_new_13791_to_sparse_13839, __active_13784_size_13811, ___D_reached_13768_new_13791_stored_13812, __active_13784_est_13813, __active_13784_use_dense_13810, __active_13784_stored_13814, __active_13784_size_13815, __active_13784_to_sparse_13816, __active_13784_in_alt_13817, ___D_reached_13768_new_13791_in_alt_13840, _G_L_13757, _G_H_13760, _D_reached_13775, _bucket_13771, _remaining_13772, _condition_13779, _init_arg_13798, _active_13786, __active_13786_nnz_count_13844, _init_arg_13800, __D_reached_13775_new_13796, ___D_reached_13775_new_13796_nnz_count_13856, _init_arg_13842, __active_13786_alt_13841, _init_arg_13854, ___D_reached_13775_new_13796_alt_13853, __G_L_13757_stored_13861, __G_L_13757_stored_13870, _lo_13773, _hi_13774, __D_bucket_13755_prev_13785, _changed_13797, __active_13786_in_dense_13843, ___D_reached_13775_new_13796_in_dense_13855, ___D_reached_13775_new_13796_size_13858, __active_13786_stored_13859, __G_L_13757_size_13860, ___D_reached_13775_new_13796_est_13862, ___D_reached_13775_new_13796_use_dense_13857, ___D_reached_13775_new_13796_stored_13863, ___D_reached_13775_new_13796_size_13864, ___D_reached_13775_new_13796_to_sparse_13865, ___D_reached_13775_new_13796_size_13867, ___active_13786_alt_13841_stored_13868, __G_L_13757_size_13869, ___D_reached_13775_new_13796_est_13871, ___D_reached_13775_new_13796_use_dense_13866, ___D_reached_13775_new_13796_stored_13872, ___D_reached_13775_new_13796_size_13873, ___D_reached_13775_new_13796_to_sparse_13874, __active_13786_size_13846, ___D_reached_13775_new_13796_stored_13847, __active_13786_est_13848, __active_13786_use_dense_13845, __active_13786_stored_13849, __active_13786_size_13850, __active_13786_to_sparse_13851, __active_13786_in_alt_13852, ___D_reached_13775_new_13796_in_alt_13875, _D_reached_heavy_13777, _active_13790, _D_prev_13789, __active_13790_nnz_count_13879, _init_arg_13805, _D_new_new_13801, __D_new_new_13801_nnz_count_13892, _changed_13802, _init_arg_13877, __active_13790_alt_13876, __active_13790_in_dense_13878, _init_arg_13890, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, _G_stored_13897, _G_stored_13906, __D_new_new_13801_size_13894, __active_13790_stored_13895, _G_size_13896, __D_new_new_13801_est_13898, __D_new_new_13801_use_dense_13893, __D_new_new_13801_stored_13899, __D_new_new_13801_size_13900, __D_new_new_13801_to_sparse_13901, __D_new_new_13801_size_13903, ___active_13790_alt_13876_stored_13904, _G_size_13905, __D_new_new_13801_est_13907, __D_new_new_13801_use_dense_13902, __D_new_new_13801_stored_13908, __D_new_new_13801_size_13909, __D_new_new_13801_to_sparse_13910, __active_13790_size_13881, _D_stored_13882, __D_new_new_13801_stored_13883, __active_13790_est_13884, __active_13790_use_dense_13880, __active_13790_stored_13885, __active_13790_size_13886, __active_13790_to_sparse_13887, __active_13790_in_alt_13888, __D_new_new_13801_in_alt_13911
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13781 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13782 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_13782, D, D_new, G, ) = kernel_ca3dd9eea0a543e0a2301cb03b1dc3cb(D, source, G, D_new, _ok_13781, _condition_13782, finch_size(G, 0), finch_size(G, 1))
    _ok_13781 = glam_release!(_ok_13781, glam_args)
    if _condition_13782[]
        _condition_13782 = glam_release!(_condition_13782, glam_args)
        _delta_13753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13754 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_delta_13753, _start_13754, D, G, ) = kernel_ebf37e938fcd46cabf04d2327e43b8f3(D, G, _delta_13753, _start_13754, finch_size(D, 0))
        D_new = glam_release!(D_new, glam_args)
        _init_arg_13756 = glam_size(D, 0)
        _D_bucket_13755 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13756[]))), Int(_init_arg_13756[])))
        _ok_13763 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13780 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_bucket_13755, _condition_13780, _delta_13753, _init_arg_13756, _start_13754, D, G, ) = kernel_d3ff5f7ac2cc46c0870fabd6e1a47f65(G, _delta_13753, _D_bucket_13755, _init_arg_13756, _start_13754, D, _ok_13763, _condition_13780, finch_size(G, 0), finch_size(G, 1))
        _ok_13763 = glam_release!(_ok_13763, glam_args)
        if _condition_13780[]
            _condition_13780 = glam_release!(_condition_13780, glam_args)
            _D_reached_13768 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13756[]))), Int(_init_arg_13756[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13756[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13756 = glam_release!(_init_arg_13756, glam_args)
            _bucket_13764 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13765 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13770 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13755, _D_reached_13768, _bucket_13764, _condition_13770, _delta_13753, _start_13754, D, G, ) = kernel_1e460ca01c0547929d2a5a4088e157e2(_D_bucket_13755, _D_reached_13768, _delta_13753, _start_13754, D, G, _bucket_13764, _remaining_13765, _condition_13770)
            _remaining_13765 = glam_release!(_remaining_13765, glam_args)
            _init_arg_13793 = glam_size(_D_bucket_13755, 0)
            _D_bucket_13755 = glam_release!(_D_bucket_13755, glam_args)
            _active_13784 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13793[]))), Int(_init_arg_13793[])))
            _init_arg_13793 = glam_release!(_init_arg_13793, glam_args)
            __active_13784_nnz_count_13809 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13784_nnz_count_13809 = glam_release!(__active_13784_nnz_count_13809, glam_args)
            _init_arg_13795 = glam_size(_D_reached_13768, 0)
            _D_reached_13768 = glam_release!(_D_reached_13768, glam_args)
            __D_reached_13768_new_13791 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13795[]))), Int(_init_arg_13795[])))
            _init_arg_13795 = glam_release!(_init_arg_13795, glam_args)
            ___D_reached_13768_new_13791_nnz_count_13821 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_13807 = glam_size(_active_13784, 0)
            _active_13784 = glam_release!(_active_13784, glam_args)
            __active_13784_alt_13806 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13807[]))), Int(_init_arg_13807[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13807[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13807 = glam_release!(_init_arg_13807, glam_args)
            _init_arg_13819 = glam_size(__D_reached_13768_new_13791, 0)
            ___D_reached_13768_new_13791_alt_13818 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13819[]))), Int(_init_arg_13819[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13819[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13819 = glam_release!(_init_arg_13819, glam_args)
            _G_stored_13826 = glam_dimension_size(G, 1)
            _G_stored_13835 = glam_dimension_size(G, 1)
            while _condition_13770[]
                _condition_13770 = glam_release!(_condition_13770, glam_args)
                _lo_13766 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13767 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_13784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13755_prev_13783 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_13792 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13784_in_dense_13808 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_13768_new_13791_in_dense_13820 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13784_nnz_count_13809 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_in_dense_13808, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _changed_13792, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_nnz_count_13809, ) = kernel_e7fc3b4947cd4661bd7461a136efd2d6(_start_13754, _bucket_13764, _delta_13753, D, ___D_reached_13768_new_13791_alt_13818, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, G, _lo_13766, _hi_13767, _active_13784, __D_bucket_13755_prev_13783, _changed_13792, __active_13784_in_dense_13808, ___D_reached_13768_new_13791_in_dense_13820, __active_13784_nnz_count_13809, finch_size(D, 0))
                while _changed_13792[]
                    _changed_13792 = glam_release!(_changed_13792, glam_args)
                    ___D_reached_13768_new_13791_in_dense_13820 = glam_release!(___D_reached_13768_new_13791_in_dense_13820, glam_args)
                    if __active_13784_in_dense_13808[]
                        __active_13784_in_dense_13808 = glam_release!(__active_13784_in_dense_13808, glam_args)
                        ___D_reached_13768_new_13791_size_13823 = glam_size(__D_reached_13768_new_13791, 0)
                        __active_13784_stored_13824 = glam_nnz(_active_13784, __active_13784_nnz_count_13809, 0)
                        _G_size_13825 = glam_size(G, 0)
                        ___D_reached_13768_new_13791_est_13827 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13768_new_13791_use_dense_13822 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_use_dense_13822, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_5258305bbf674b668de645f1c94c28bf(__active_13784_stored_13824, _G_size_13825, _G_stored_13826, ___D_reached_13768_new_13791_size_13823, ___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_est_13827, ___D_reached_13768_new_13791_use_dense_13822)
                        ___D_reached_13768_new_13791_est_13827 = glam_release!(___D_reached_13768_new_13791_est_13827, glam_args)
                        ___D_reached_13768_new_13791_size_13823 = glam_release!(___D_reached_13768_new_13791_size_13823, glam_args)
                        __active_13784_stored_13824 = glam_release!(__active_13784_stored_13824, glam_args)
                        _G_size_13825 = glam_release!(_G_size_13825, glam_args)
                        if ___D_reached_13768_new_13791_use_dense_13822[]
                            ___D_reached_13768_new_13791_nnz_count_13821 = glam_release!(___D_reached_13768_new_13791_nnz_count_13821, glam_args)
                            __D_reached_13768_new_13791 = glam_release!(__D_reached_13768_new_13791, glam_args)
                            __D_reached_13768_new_13791 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_13768_new_13791_nnz_count_13821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_nnz_count_13821, ) = kernel_2cd4b60c06bb4ab59a41155b740947b2(_active_13784, G, ___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, __D_reached_13768_new_13791, ___D_reached_13768_new_13791_nnz_count_13821, finch_size(_active_13784, 0), finch_size(G, 1))
                            ___D_reached_13768_new_13791_use_dense_13822 = glam_release!(___D_reached_13768_new_13791_use_dense_13822, glam_args)
                            ___D_reached_13768_new_13791_stored_13828 = glam_nnz(__D_reached_13768_new_13791, ___D_reached_13768_new_13791_nnz_count_13821, 0)
                            ___D_reached_13768_new_13791_size_13829 = glam_size(__D_reached_13768_new_13791, 0)
                            ___D_reached_13768_new_13791_use_dense_13822 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13768_new_13791_to_sparse_13830 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_to_sparse_13830, ___D_reached_13768_new_13791_use_dense_13822, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_7435294bd1ed4f6c9cdfd8c48232c419(___D_reached_13768_new_13791_stored_13828, ___D_reached_13768_new_13791_size_13829, ___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_use_dense_13822, ___D_reached_13768_new_13791_to_sparse_13830)
                            ___D_reached_13768_new_13791_size_13829 = glam_release!(___D_reached_13768_new_13791_size_13829, glam_args)
                            ___D_reached_13768_new_13791_stored_13828 = glam_release!(___D_reached_13768_new_13791_stored_13828, glam_args)
                            if ___D_reached_13768_new_13791_to_sparse_13830[]
                                ___D_reached_13768_new_13791_to_sparse_13830 = glam_release!(___D_reached_13768_new_13791_to_sparse_13830, glam_args)
                                ___D_reached_13768_new_13791_alt_13818 = glam_release!(___D_reached_13768_new_13791_alt_13818, glam_args)
                                ___D_reached_13768_new_13791_alt_13818 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13768_new_13791, 0), ))
                                (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_use_dense_13822, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_3e165ef642084a39ab8020963e11cb7d(__D_reached_13768_new_13791, ___D_reached_13768_new_13791_use_dense_13822, __D_bucket_13755_prev_13783, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_alt_13818, finch_size(__D_reached_13768_new_13791, 0))
                            else
                                ___D_reached_13768_new_13791_to_sparse_13830 = glam_release!(___D_reached_13768_new_13791_to_sparse_13830, glam_args)
                            end
                        else
                            ___D_reached_13768_new_13791_alt_13818 = glam_release!(___D_reached_13768_new_13791_alt_13818, glam_args)
                            ___D_reached_13768_new_13791_alt_13818 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_use_dense_13822, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_9b3a6cb7384c4784a90e39ce4912d625(_active_13784, G, ___D_reached_13768_new_13791_use_dense_13822, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, ___D_reached_13768_new_13791_alt_13818, finch_size(_active_13784, 0), finch_size(G, 1))
                        end
                        ___D_reached_13768_new_13791_in_dense_13820 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_6ea6621f7c86495b872e26f0f3f6e1d3(___D_reached_13768_new_13791_use_dense_13822, ___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_in_dense_13820)
                        ___D_reached_13768_new_13791_use_dense_13822 = glam_release!(___D_reached_13768_new_13791_use_dense_13822, glam_args)
                    else
                        __active_13784_in_dense_13808 = glam_release!(__active_13784_in_dense_13808, glam_args)
                        ___D_reached_13768_new_13791_size_13832 = glam_size(__D_reached_13768_new_13791, 0)
                        ___active_13784_alt_13806_stored_13833 = glam_dimension_size(__active_13784_alt_13806, 0)
                        _G_size_13834 = glam_size(G, 0)
                        ___D_reached_13768_new_13791_est_13836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13768_new_13791_use_dense_13831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_use_dense_13831, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_4df083cf10a545eaa03d79dfe5eb5649(___active_13784_alt_13806_stored_13833, _G_size_13834, _G_stored_13835, ___D_reached_13768_new_13791_size_13832, ___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_est_13836, ___D_reached_13768_new_13791_use_dense_13831)
                        ___D_reached_13768_new_13791_est_13836 = glam_release!(___D_reached_13768_new_13791_est_13836, glam_args)
                        ___D_reached_13768_new_13791_size_13832 = glam_release!(___D_reached_13768_new_13791_size_13832, glam_args)
                        ___active_13784_alt_13806_stored_13833 = glam_release!(___active_13784_alt_13806_stored_13833, glam_args)
                        _G_size_13834 = glam_release!(_G_size_13834, glam_args)
                        if ___D_reached_13768_new_13791_use_dense_13831[]
                            ___D_reached_13768_new_13791_nnz_count_13821 = glam_release!(___D_reached_13768_new_13791_nnz_count_13821, glam_args)
                            __D_reached_13768_new_13791 = glam_release!(__D_reached_13768_new_13791, glam_args)
                            __D_reached_13768_new_13791 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_13768_new_13791_nnz_count_13821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_nnz_count_13821, ) = kernel_3e3396aae6234cf88d2468b57b6d5412(__active_13784_alt_13806, G, ___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, __D_reached_13768_new_13791, ___D_reached_13768_new_13791_nnz_count_13821, finch_size(__active_13784_alt_13806, 0), finch_size(G, 1))
                            ___D_reached_13768_new_13791_use_dense_13831 = glam_release!(___D_reached_13768_new_13791_use_dense_13831, glam_args)
                            ___D_reached_13768_new_13791_stored_13837 = glam_nnz(__D_reached_13768_new_13791, ___D_reached_13768_new_13791_nnz_count_13821, 0)
                            ___D_reached_13768_new_13791_size_13838 = glam_size(__D_reached_13768_new_13791, 0)
                            ___D_reached_13768_new_13791_use_dense_13831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13768_new_13791_to_sparse_13839 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_to_sparse_13839, ___D_reached_13768_new_13791_use_dense_13831, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_7435294bd1ed4f6c9cdfd8c48232c419(___D_reached_13768_new_13791_stored_13837, ___D_reached_13768_new_13791_size_13838, ___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_use_dense_13831, ___D_reached_13768_new_13791_to_sparse_13839)
                            ___D_reached_13768_new_13791_size_13838 = glam_release!(___D_reached_13768_new_13791_size_13838, glam_args)
                            ___D_reached_13768_new_13791_stored_13837 = glam_release!(___D_reached_13768_new_13791_stored_13837, glam_args)
                            if ___D_reached_13768_new_13791_to_sparse_13839[]
                                ___D_reached_13768_new_13791_to_sparse_13839 = glam_release!(___D_reached_13768_new_13791_to_sparse_13839, glam_args)
                                ___D_reached_13768_new_13791_alt_13818 = glam_release!(___D_reached_13768_new_13791_alt_13818, glam_args)
                                ___D_reached_13768_new_13791_alt_13818 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13768_new_13791, 0), ))
                                (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_use_dense_13831, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_3e165ef642084a39ab8020963e11cb7d(__D_reached_13768_new_13791, ___D_reached_13768_new_13791_use_dense_13831, __D_bucket_13755_prev_13783, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_alt_13818, finch_size(__D_reached_13768_new_13791, 0))
                            else
                                ___D_reached_13768_new_13791_to_sparse_13839 = glam_release!(___D_reached_13768_new_13791_to_sparse_13839, glam_args)
                            end
                        else
                            ___D_reached_13768_new_13791_alt_13818 = glam_release!(___D_reached_13768_new_13791_alt_13818, glam_args)
                            ___D_reached_13768_new_13791_alt_13818 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_use_dense_13831, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_ee937f6117ec48c08811841896e2131a(__active_13784_alt_13806, G, ___D_reached_13768_new_13791_use_dense_13831, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, ___D_reached_13768_new_13791_alt_13818, finch_size(__active_13784_alt_13806, 0), finch_size(G, 1))
                        end
                        ___D_reached_13768_new_13791_in_dense_13820 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_6ea6621f7c86495b872e26f0f3f6e1d3(___D_reached_13768_new_13791_use_dense_13831, ___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ___D_reached_13768_new_13791_in_dense_13820)
                        ___D_reached_13768_new_13791_use_dense_13831 = glam_release!(___D_reached_13768_new_13791_use_dense_13831, glam_args)
                    end
                    if ___D_reached_13768_new_13791_in_dense_13820[]
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_0231baa92ac446138087b350e6a79bd0(D, __D_reached_13768_new_13791, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, G, finch_size(D, 0))
                        __active_13784_size_13811 = glam_size(_active_13784, 0)
                        ___D_reached_13768_new_13791_stored_13812 = glam_nnz(__D_reached_13768_new_13791, ___D_reached_13768_new_13791_nnz_count_13821, 0)
                        __active_13784_est_13813 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13784_use_dense_13810 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_b67ffe5b28784e4ab6c802976bbe0bfa(___D_reached_13768_new_13791_stored_13812, __active_13784_size_13811, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_est_13813, __active_13784_use_dense_13810)
                        ___D_reached_13768_new_13791_stored_13812 = glam_release!(___D_reached_13768_new_13791_stored_13812, glam_args)
                        __active_13784_est_13813 = glam_release!(__active_13784_est_13813, glam_args)
                        __active_13784_size_13811 = glam_release!(__active_13784_size_13811, glam_args)
                        if __active_13784_use_dense_13810[]
                            __active_13784_nnz_count_13809 = glam_release!(__active_13784_nnz_count_13809, glam_args)
                            _active_13784 = glam_release!(_active_13784, glam_args)
                            _active_13784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13768_new_13791, 0), ))
                            __active_13784_nnz_count_13809 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_nnz_count_13809, ) = kernel_7253db40ed6641349baadce49dcb3b54(__D_reached_13768_new_13791, __D_bucket_13755_prev_13783, D, _lo_13766, _hi_13767, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, G, _active_13784, __active_13784_nnz_count_13809, finch_size(__D_reached_13768_new_13791, 0))
                            __active_13784_use_dense_13810 = glam_release!(__active_13784_use_dense_13810, glam_args)
                            __active_13784_stored_13814 = glam_nnz(_active_13784, __active_13784_nnz_count_13809, 0)
                            __active_13784_size_13815 = glam_size(_active_13784, 0)
                            __active_13784_use_dense_13810 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13784_to_sparse_13816 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_to_sparse_13816, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_c90278c601994f05aa485aeb90117207(__active_13784_stored_13814, __active_13784_size_13815, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_use_dense_13810, __active_13784_to_sparse_13816)
                            __active_13784_size_13815 = glam_release!(__active_13784_size_13815, glam_args)
                            __active_13784_stored_13814 = glam_release!(__active_13784_stored_13814, glam_args)
                            if __active_13784_to_sparse_13816[]
                                __active_13784_to_sparse_13816 = glam_release!(__active_13784_to_sparse_13816, glam_args)
                                __active_13784_alt_13806 = glam_release!(__active_13784_alt_13806, glam_args)
                                __active_13784_alt_13806 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13784, 0), ))
                                (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_e06453efa46f4972a385b1754c987b1b(_active_13784, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_alt_13806, finch_size(_active_13784, 0))
                            else
                                __active_13784_to_sparse_13816 = glam_release!(__active_13784_to_sparse_13816, glam_args)
                            end
                        else
                            __active_13784_alt_13806 = glam_release!(__active_13784_alt_13806, glam_args)
                            __active_13784_alt_13806 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13768_new_13791, 0), ))
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_73af8527231544fe866b690be5078a7d(__D_reached_13768_new_13791, __D_bucket_13755_prev_13783, D, _lo_13766, _hi_13767, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _start_13754, G, __active_13784_alt_13806, finch_size(__D_reached_13768_new_13791, 0))
                        end
                    else
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_0c6a3cebf9364dd2ae20bf2292f469fe(D, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, G, finch_size(D, 0))
                        __active_13784_size_13811 = glam_size(_active_13784, 0)
                        ___D_reached_13768_new_13791_stored_13812 = glam_dimension_size(___D_reached_13768_new_13791_alt_13818, 0)
                        __active_13784_est_13813 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13784_use_dense_13810 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_b67ffe5b28784e4ab6c802976bbe0bfa(___D_reached_13768_new_13791_stored_13812, __active_13784_size_13811, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_est_13813, __active_13784_use_dense_13810)
                        ___D_reached_13768_new_13791_stored_13812 = glam_release!(___D_reached_13768_new_13791_stored_13812, glam_args)
                        __active_13784_est_13813 = glam_release!(__active_13784_est_13813, glam_args)
                        __active_13784_size_13811 = glam_release!(__active_13784_size_13811, glam_args)
                        if __active_13784_use_dense_13810[]
                            __active_13784_nnz_count_13809 = glam_release!(__active_13784_nnz_count_13809, glam_args)
                            _active_13784 = glam_release!(_active_13784, glam_args)
                            _active_13784 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13768_new_13791_alt_13818, 0), ))
                            __active_13784_nnz_count_13809 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_nnz_count_13809, ) = kernel_533a7cfe76654b6a93d405f3cc559d37(___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, D, _lo_13766, _hi_13767, ___D_reached_13768_new_13791_in_dense_13820, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, G, _active_13784, __active_13784_nnz_count_13809, finch_size(___D_reached_13768_new_13791_alt_13818, 0))
                            __active_13784_use_dense_13810 = glam_release!(__active_13784_use_dense_13810, glam_args)
                            __active_13784_stored_13814 = glam_nnz(_active_13784, __active_13784_nnz_count_13809, 0)
                            __active_13784_size_13815 = glam_size(_active_13784, 0)
                            __active_13784_use_dense_13810 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13784_to_sparse_13816 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_to_sparse_13816, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_c90278c601994f05aa485aeb90117207(__active_13784_stored_13814, __active_13784_size_13815, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_use_dense_13810, __active_13784_to_sparse_13816)
                            __active_13784_size_13815 = glam_release!(__active_13784_size_13815, glam_args)
                            __active_13784_stored_13814 = glam_release!(__active_13784_stored_13814, glam_args)
                            if __active_13784_to_sparse_13816[]
                                __active_13784_to_sparse_13816 = glam_release!(__active_13784_to_sparse_13816, glam_args)
                                __active_13784_alt_13806 = glam_release!(__active_13784_alt_13806, glam_args)
                                __active_13784_alt_13806 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13784, 0), ))
                                (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_e06453efa46f4972a385b1754c987b1b(_active_13784, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_alt_13806, finch_size(_active_13784, 0))
                            else
                                __active_13784_to_sparse_13816 = glam_release!(__active_13784_to_sparse_13816, glam_args)
                            end
                        else
                            __active_13784_alt_13806 = glam_release!(__active_13784_alt_13806, glam_args)
                            __active_13784_alt_13806 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_13768_new_13791_alt_13818, 0), ))
                            (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_0c877e3a5276448cb10219e94eaf0a02(___D_reached_13768_new_13791_alt_13818, __D_bucket_13755_prev_13783, D, _lo_13766, _hi_13767, ___D_reached_13768_new_13791_in_dense_13820, __D_reached_13768_new_13791, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _start_13754, G, __active_13784_alt_13806, finch_size(___D_reached_13768_new_13791_alt_13818, 0))
                        end
                    end
                    __active_13784_in_dense_13808 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_in_dense_13808, __active_13784_use_dense_13810, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_fec8fe2301ef421bbb6454ddab15ccc6(__active_13784_use_dense_13810, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, __active_13784_in_dense_13808)
                    if __active_13784_use_dense_13810[]
                        __active_13784_use_dense_13810 = glam_release!(__active_13784_use_dense_13810, glam_args)
                        _changed_13792 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_in_dense_13808, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _changed_13792, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_25bd985101db4d6ea3b2a3ff90aaab0b(_active_13784, D, _lo_13766, _hi_13767, __D_bucket_13755_prev_13783, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_in_dense_13808, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, G, _changed_13792, finch_size(_active_13784, 0))
                    else
                        __active_13784_use_dense_13810 = glam_release!(__active_13784_use_dense_13810, glam_args)
                        _changed_13792 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_bucket_13755_prev_13783, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_in_dense_13808, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _changed_13792, _delta_13753, _hi_13767, _lo_13766, _start_13754, D, G, ) = kernel_735b209a763b490d923c750b830d88dc(__active_13784_alt_13806, D, _lo_13766, _hi_13767, __D_bucket_13755_prev_13783, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_reached_13768_new_13791, __active_13784_in_dense_13808, _G_stored_13826, _G_stored_13835, _active_13784, _bucket_13764, _delta_13753, _start_13754, G, _changed_13792, finch_size(__active_13784_alt_13806, 0))
                    end
                end
                _changed_13792 = glam_release!(_changed_13792, glam_args)
                __active_13784_in_alt_13817 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_reached_13768_new_13791, __active_13784_alt_13806, __active_13784_in_alt_13817, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, D, G, ) = kernel_92dbe658d31f4e3d9508ea728f246fc6(__active_13784_in_dense_13808, ___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_dense_13820, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, D, G, __active_13784_in_alt_13817)
                __D_bucket_13755_prev_13783 = glam_release!(__D_bucket_13755_prev_13783, glam_args)
                __active_13784_in_dense_13808 = glam_release!(__active_13784_in_dense_13808, glam_args)
                __active_13784_nnz_count_13809 = glam_release!(__active_13784_nnz_count_13809, glam_args)
                _active_13784 = glam_release!(_active_13784, glam_args)
                _hi_13767 = glam_release!(_hi_13767, glam_args)
                _lo_13766 = glam_release!(_lo_13766, glam_args)
                if __active_13784_in_alt_13817[]
                    __active_13784_in_alt_13817 = glam_release!(__active_13784_in_alt_13817, glam_args)
                else
                    __active_13784_in_alt_13817 = glam_release!(__active_13784_in_alt_13817, glam_args)
                end
                ___D_reached_13768_new_13791_in_alt_13840 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13768_new_13791_alt_13818, ___D_reached_13768_new_13791_in_alt_13840, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, D, G, ) = kernel_5585f2cf12224ad18524b8ddb13948c2(___D_reached_13768_new_13791_in_dense_13820, ___D_reached_13768_new_13791_alt_13818, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, D, G, ___D_reached_13768_new_13791_in_alt_13840)
                ___D_reached_13768_new_13791_in_dense_13820 = glam_release!(___D_reached_13768_new_13791_in_dense_13820, glam_args)
                if ___D_reached_13768_new_13791_in_alt_13840[]
                    ___D_reached_13768_new_13791_in_alt_13840 = glam_release!(___D_reached_13768_new_13791_in_alt_13840, glam_args)
                    ___D_reached_13768_new_13791_nnz_count_13821 = glam_release!(___D_reached_13768_new_13791_nnz_count_13821, glam_args)
                    __D_reached_13768_new_13791 = glam_release!(__D_reached_13768_new_13791, glam_args)
                    __D_reached_13768_new_13791 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13768_new_13791_alt_13818, 0), ))
                    ___D_reached_13768_new_13791_nnz_count_13821 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (___D_reached_13768_new_13791_alt_13818, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, D, G, ___D_reached_13768_new_13791_nnz_count_13821, ) = kernel_a40b588bbec94328b12dc2f6c515e230(___D_reached_13768_new_13791_alt_13818, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _delta_13753, _start_13754, D, G, __D_reached_13768_new_13791, ___D_reached_13768_new_13791_nnz_count_13821, finch_size(___D_reached_13768_new_13791_alt_13818, 0))
                else
                    ___D_reached_13768_new_13791_in_alt_13840 = glam_release!(___D_reached_13768_new_13791_in_alt_13840, glam_args)
                end
                _remaining_13765 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13770 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13768_new_13791_alt_13818, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, _bucket_13764, _condition_13770, _delta_13753, _start_13754, D, G, ) = kernel_4bcf1c8bd229428c831f785b20d50200(_bucket_13764, D, _start_13754, _delta_13753, ___D_reached_13768_new_13791_alt_13818, __D_reached_13768_new_13791, __active_13784_alt_13806, _G_stored_13826, _G_stored_13835, G, _remaining_13765, _condition_13770, finch_size(D, 0))
                _remaining_13765 = glam_release!(_remaining_13765, glam_args)
            end
            _condition_13770 = glam_release!(_condition_13770, glam_args)
            ___D_reached_13768_new_13791_alt_13818 = glam_release!(___D_reached_13768_new_13791_alt_13818, glam_args)
            ___D_reached_13768_new_13791_nnz_count_13821 = glam_release!(___D_reached_13768_new_13791_nnz_count_13821, glam_args)
            __D_reached_13768_new_13791 = glam_release!(__D_reached_13768_new_13791, glam_args)
            __active_13784_alt_13806 = glam_release!(__active_13784_alt_13806, glam_args)
            _G_stored_13826 = glam_release!(_G_stored_13826, glam_args)
            _G_stored_13835 = glam_release!(_G_stored_13835, glam_args)
            _bucket_13764 = glam_release!(_bucket_13764, glam_args)
            _delta_13753 = glam_release!(_delta_13753, glam_args)
            _start_13754 = glam_release!(_start_13754, glam_args)
        else
            _condition_13780 = glam_release!(_condition_13780, glam_args)
            _G_L_13757 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13760 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (_D_bucket_13755, _G_H_13760, _G_L_13757, _delta_13753, _init_arg_13756, _start_13754, D, ) = kernel_277db1dbf3ff40878ecda17f087bfb33(_delta_13753, G, _D_bucket_13755, _init_arg_13756, _start_13754, D, _G_L_13757, _G_H_13760, finch_size(G, 0), finch_size(G, 1))
            _D_reached_13775 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13756[]))), Int(_init_arg_13756[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13756[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13756 = glam_release!(_init_arg_13756, glam_args)
            _bucket_13771 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13772 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13779 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13755, _D_reached_13775, _G_H_13760, _G_L_13757, _bucket_13771, _condition_13779, _delta_13753, _start_13754, D, ) = kernel_0a729213aabd449b897b3832054331e0(_D_bucket_13755, _D_reached_13775, _G_H_13760, _G_L_13757, _delta_13753, _start_13754, D, _bucket_13771, _remaining_13772, _condition_13779)
            _remaining_13772 = glam_release!(_remaining_13772, glam_args)
            _init_arg_13798 = glam_size(_D_bucket_13755, 0)
            _D_bucket_13755 = glam_release!(_D_bucket_13755, glam_args)
            _active_13786 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13798[]))), Int(_init_arg_13798[])))
            _init_arg_13798 = glam_release!(_init_arg_13798, glam_args)
            __active_13786_nnz_count_13844 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13786_nnz_count_13844 = glam_release!(__active_13786_nnz_count_13844, glam_args)
            _init_arg_13800 = glam_size(_D_reached_13775, 0)
            _D_reached_13775 = glam_release!(_D_reached_13775, glam_args)
            __D_reached_13775_new_13796 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13800[]))), Int(_init_arg_13800[])))
            _init_arg_13800 = glam_release!(_init_arg_13800, glam_args)
            ___D_reached_13775_new_13796_nnz_count_13856 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_13842 = glam_size(_active_13786, 0)
            _active_13786 = glam_release!(_active_13786, glam_args)
            __active_13786_alt_13841 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13842[]))), Int(_init_arg_13842[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13842[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13842 = glam_release!(_init_arg_13842, glam_args)
            _init_arg_13854 = glam_size(__D_reached_13775_new_13796, 0)
            ___D_reached_13775_new_13796_alt_13853 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13854[]))), Int(_init_arg_13854[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13854[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13854 = glam_release!(_init_arg_13854, glam_args)
            __G_L_13757_stored_13861 = glam_dimension_size(_G_L_13757, 1)
            __G_L_13757_stored_13870 = glam_dimension_size(_G_L_13757, 1)
            while _condition_13779[]
                _condition_13779 = glam_release!(_condition_13779, glam_args)
                _lo_13773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13774 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_13786 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13755_prev_13785 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_13797 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13786_in_dense_13843 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_13775_new_13796_in_dense_13855 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13786_nnz_count_13844 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_in_dense_13843, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _changed_13797, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_nnz_count_13844, ) = kernel_5346f108553e4892b10a169ef4e7d9b5(_start_13754, _bucket_13771, _delta_13753, D, ___D_reached_13775_new_13796_alt_13853, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _lo_13773, _hi_13774, _active_13786, __D_bucket_13755_prev_13785, _changed_13797, __active_13786_in_dense_13843, ___D_reached_13775_new_13796_in_dense_13855, __active_13786_nnz_count_13844, finch_size(D, 0))
                while _changed_13797[]
                    _changed_13797 = glam_release!(_changed_13797, glam_args)
                    ___D_reached_13775_new_13796_in_dense_13855 = glam_release!(___D_reached_13775_new_13796_in_dense_13855, glam_args)
                    if __active_13786_in_dense_13843[]
                        __active_13786_in_dense_13843 = glam_release!(__active_13786_in_dense_13843, glam_args)
                        ___D_reached_13775_new_13796_size_13858 = glam_size(__D_reached_13775_new_13796, 0)
                        __active_13786_stored_13859 = glam_nnz(_active_13786, __active_13786_nnz_count_13844, 0)
                        __G_L_13757_size_13860 = glam_size(_G_L_13757, 0)
                        ___D_reached_13775_new_13796_est_13862 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13775_new_13796_use_dense_13857 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_use_dense_13857, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_482990bb96f94029bd720e03c4eb3119(__active_13786_stored_13859, __G_L_13757_size_13860, __G_L_13757_stored_13861, ___D_reached_13775_new_13796_size_13858, ___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_est_13862, ___D_reached_13775_new_13796_use_dense_13857)
                        ___D_reached_13775_new_13796_est_13862 = glam_release!(___D_reached_13775_new_13796_est_13862, glam_args)
                        ___D_reached_13775_new_13796_size_13858 = glam_release!(___D_reached_13775_new_13796_size_13858, glam_args)
                        __G_L_13757_size_13860 = glam_release!(__G_L_13757_size_13860, glam_args)
                        __active_13786_stored_13859 = glam_release!(__active_13786_stored_13859, glam_args)
                        if ___D_reached_13775_new_13796_use_dense_13857[]
                            ___D_reached_13775_new_13796_nnz_count_13856 = glam_release!(___D_reached_13775_new_13796_nnz_count_13856, glam_args)
                            __D_reached_13775_new_13796 = glam_release!(__D_reached_13775_new_13796, glam_args)
                            __D_reached_13775_new_13796 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13757, 1), ))
                            ___D_reached_13775_new_13796_nnz_count_13856 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_nnz_count_13856, ) = kernel_25660af7650f46709e392c89f624f519(_active_13786, _G_L_13757, ___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __D_reached_13775_new_13796, ___D_reached_13775_new_13796_nnz_count_13856, finch_size(_active_13786, 0), finch_size(_G_L_13757, 1))
                            ___D_reached_13775_new_13796_use_dense_13857 = glam_release!(___D_reached_13775_new_13796_use_dense_13857, glam_args)
                            ___D_reached_13775_new_13796_stored_13863 = glam_nnz(__D_reached_13775_new_13796, ___D_reached_13775_new_13796_nnz_count_13856, 0)
                            ___D_reached_13775_new_13796_size_13864 = glam_size(__D_reached_13775_new_13796, 0)
                            ___D_reached_13775_new_13796_use_dense_13857 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13775_new_13796_to_sparse_13865 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_to_sparse_13865, ___D_reached_13775_new_13796_use_dense_13857, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_bc3695328af040efa59653f84e8b0143(___D_reached_13775_new_13796_stored_13863, ___D_reached_13775_new_13796_size_13864, ___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_use_dense_13857, ___D_reached_13775_new_13796_to_sparse_13865)
                            ___D_reached_13775_new_13796_size_13864 = glam_release!(___D_reached_13775_new_13796_size_13864, glam_args)
                            ___D_reached_13775_new_13796_stored_13863 = glam_release!(___D_reached_13775_new_13796_stored_13863, glam_args)
                            if ___D_reached_13775_new_13796_to_sparse_13865[]
                                ___D_reached_13775_new_13796_to_sparse_13865 = glam_release!(___D_reached_13775_new_13796_to_sparse_13865, glam_args)
                                ___D_reached_13775_new_13796_alt_13853 = glam_release!(___D_reached_13775_new_13796_alt_13853, glam_args)
                                ___D_reached_13775_new_13796_alt_13853 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13775_new_13796, 0), ))
                                (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_use_dense_13857, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_db10c8deca584280aa1e4156fd2519d4(__D_reached_13775_new_13796, ___D_reached_13775_new_13796_use_dense_13857, __D_bucket_13755_prev_13785, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_alt_13853, finch_size(__D_reached_13775_new_13796, 0))
                            else
                                ___D_reached_13775_new_13796_to_sparse_13865 = glam_release!(___D_reached_13775_new_13796_to_sparse_13865, glam_args)
                            end
                        else
                            ___D_reached_13775_new_13796_alt_13853 = glam_release!(___D_reached_13775_new_13796_alt_13853, glam_args)
                            ___D_reached_13775_new_13796_alt_13853 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13757, 1), ))
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_use_dense_13857, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_1dd6805bbaf94968a6a0708686afbdf6(_active_13786, _G_L_13757, ___D_reached_13775_new_13796_use_dense_13857, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_alt_13853, finch_size(_active_13786, 0), finch_size(_G_L_13757, 1))
                        end
                        ___D_reached_13775_new_13796_in_dense_13855 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_23b3245b83c04aa59d687a9338f5e9d4(___D_reached_13775_new_13796_use_dense_13857, ___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_in_dense_13855)
                        ___D_reached_13775_new_13796_use_dense_13857 = glam_release!(___D_reached_13775_new_13796_use_dense_13857, glam_args)
                    else
                        __active_13786_in_dense_13843 = glam_release!(__active_13786_in_dense_13843, glam_args)
                        ___D_reached_13775_new_13796_size_13867 = glam_size(__D_reached_13775_new_13796, 0)
                        ___active_13786_alt_13841_stored_13868 = glam_dimension_size(__active_13786_alt_13841, 0)
                        __G_L_13757_size_13869 = glam_size(_G_L_13757, 0)
                        ___D_reached_13775_new_13796_est_13871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13775_new_13796_use_dense_13866 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_use_dense_13866, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_b027cb80e57144d3b48fcdc7a7eaee23(___active_13786_alt_13841_stored_13868, __G_L_13757_size_13869, __G_L_13757_stored_13870, ___D_reached_13775_new_13796_size_13867, ___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_est_13871, ___D_reached_13775_new_13796_use_dense_13866)
                        ___D_reached_13775_new_13796_est_13871 = glam_release!(___D_reached_13775_new_13796_est_13871, glam_args)
                        ___D_reached_13775_new_13796_size_13867 = glam_release!(___D_reached_13775_new_13796_size_13867, glam_args)
                        ___active_13786_alt_13841_stored_13868 = glam_release!(___active_13786_alt_13841_stored_13868, glam_args)
                        __G_L_13757_size_13869 = glam_release!(__G_L_13757_size_13869, glam_args)
                        if ___D_reached_13775_new_13796_use_dense_13866[]
                            ___D_reached_13775_new_13796_nnz_count_13856 = glam_release!(___D_reached_13775_new_13796_nnz_count_13856, glam_args)
                            __D_reached_13775_new_13796 = glam_release!(__D_reached_13775_new_13796, glam_args)
                            __D_reached_13775_new_13796 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13757, 1), ))
                            ___D_reached_13775_new_13796_nnz_count_13856 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_nnz_count_13856, ) = kernel_8b90b05cffeb427e9ee124bb09320a38(__active_13786_alt_13841, _G_L_13757, ___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __G_L_13757_stored_13861, __G_L_13757_stored_13870, _G_H_13760, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __D_reached_13775_new_13796, ___D_reached_13775_new_13796_nnz_count_13856, finch_size(__active_13786_alt_13841, 0), finch_size(_G_L_13757, 1))
                            ___D_reached_13775_new_13796_use_dense_13866 = glam_release!(___D_reached_13775_new_13796_use_dense_13866, glam_args)
                            ___D_reached_13775_new_13796_stored_13872 = glam_nnz(__D_reached_13775_new_13796, ___D_reached_13775_new_13796_nnz_count_13856, 0)
                            ___D_reached_13775_new_13796_size_13873 = glam_size(__D_reached_13775_new_13796, 0)
                            ___D_reached_13775_new_13796_use_dense_13866 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13775_new_13796_to_sparse_13874 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_to_sparse_13874, ___D_reached_13775_new_13796_use_dense_13866, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_bc3695328af040efa59653f84e8b0143(___D_reached_13775_new_13796_stored_13872, ___D_reached_13775_new_13796_size_13873, ___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_use_dense_13866, ___D_reached_13775_new_13796_to_sparse_13874)
                            ___D_reached_13775_new_13796_size_13873 = glam_release!(___D_reached_13775_new_13796_size_13873, glam_args)
                            ___D_reached_13775_new_13796_stored_13872 = glam_release!(___D_reached_13775_new_13796_stored_13872, glam_args)
                            if ___D_reached_13775_new_13796_to_sparse_13874[]
                                ___D_reached_13775_new_13796_to_sparse_13874 = glam_release!(___D_reached_13775_new_13796_to_sparse_13874, glam_args)
                                ___D_reached_13775_new_13796_alt_13853 = glam_release!(___D_reached_13775_new_13796_alt_13853, glam_args)
                                ___D_reached_13775_new_13796_alt_13853 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13775_new_13796, 0), ))
                                (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_use_dense_13866, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_db10c8deca584280aa1e4156fd2519d4(__D_reached_13775_new_13796, ___D_reached_13775_new_13796_use_dense_13866, __D_bucket_13755_prev_13785, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_alt_13853, finch_size(__D_reached_13775_new_13796, 0))
                            else
                                ___D_reached_13775_new_13796_to_sparse_13874 = glam_release!(___D_reached_13775_new_13796_to_sparse_13874, glam_args)
                            end
                        else
                            ___D_reached_13775_new_13796_alt_13853 = glam_release!(___D_reached_13775_new_13796_alt_13853, glam_args)
                            ___D_reached_13775_new_13796_alt_13853 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13757, 1), ))
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_use_dense_13866, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_757f569685c245ee8317b9b622dc1fbd(__active_13786_alt_13841, _G_L_13757, ___D_reached_13775_new_13796_use_dense_13866, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, _G_H_13760, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_alt_13853, finch_size(__active_13786_alt_13841, 0), finch_size(_G_L_13757, 1))
                        end
                        ___D_reached_13775_new_13796_in_dense_13855 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_23b3245b83c04aa59d687a9338f5e9d4(___D_reached_13775_new_13796_use_dense_13866, ___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_in_dense_13855)
                        ___D_reached_13775_new_13796_use_dense_13866 = glam_release!(___D_reached_13775_new_13796_use_dense_13866, glam_args)
                    end
                    if ___D_reached_13775_new_13796_in_dense_13855[]
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_9eb71381bb5a41bca1cb37e2cde27a43(D, __D_reached_13775_new_13796, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, finch_size(D, 0))
                        __active_13786_size_13846 = glam_size(_active_13786, 0)
                        ___D_reached_13775_new_13796_stored_13847 = glam_nnz(__D_reached_13775_new_13796, ___D_reached_13775_new_13796_nnz_count_13856, 0)
                        __active_13786_est_13848 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13786_use_dense_13845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_593fee1ef4d34be498f6db3698f080d7(___D_reached_13775_new_13796_stored_13847, __active_13786_size_13846, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_est_13848, __active_13786_use_dense_13845)
                        ___D_reached_13775_new_13796_stored_13847 = glam_release!(___D_reached_13775_new_13796_stored_13847, glam_args)
                        __active_13786_est_13848 = glam_release!(__active_13786_est_13848, glam_args)
                        __active_13786_size_13846 = glam_release!(__active_13786_size_13846, glam_args)
                        if __active_13786_use_dense_13845[]
                            __active_13786_nnz_count_13844 = glam_release!(__active_13786_nnz_count_13844, glam_args)
                            _active_13786 = glam_release!(_active_13786, glam_args)
                            _active_13786 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13775_new_13796, 0), ))
                            __active_13786_nnz_count_13844 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_nnz_count_13844, ) = kernel_457f4a8df66f4133945e3de4aa260c72(__D_reached_13775_new_13796, __D_bucket_13755_prev_13785, D, _lo_13773, _hi_13774, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _start_13754, _active_13786, __active_13786_nnz_count_13844, finch_size(__D_reached_13775_new_13796, 0))
                            __active_13786_use_dense_13845 = glam_release!(__active_13786_use_dense_13845, glam_args)
                            __active_13786_stored_13849 = glam_nnz(_active_13786, __active_13786_nnz_count_13844, 0)
                            __active_13786_size_13850 = glam_size(_active_13786, 0)
                            __active_13786_use_dense_13845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13786_to_sparse_13851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_to_sparse_13851, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_e6f3575e75d84e92b7cb507e7bbc78fe(__active_13786_stored_13849, __active_13786_size_13850, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_use_dense_13845, __active_13786_to_sparse_13851)
                            __active_13786_size_13850 = glam_release!(__active_13786_size_13850, glam_args)
                            __active_13786_stored_13849 = glam_release!(__active_13786_stored_13849, glam_args)
                            if __active_13786_to_sparse_13851[]
                                __active_13786_to_sparse_13851 = glam_release!(__active_13786_to_sparse_13851, glam_args)
                                __active_13786_alt_13841 = glam_release!(__active_13786_alt_13841, glam_args)
                                __active_13786_alt_13841 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13786, 0), ))
                                (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_02f932ba494347d8ad80772bb5195622(_active_13786, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_alt_13841, finch_size(_active_13786, 0))
                            else
                                __active_13786_to_sparse_13851 = glam_release!(__active_13786_to_sparse_13851, glam_args)
                            end
                        else
                            __active_13786_alt_13841 = glam_release!(__active_13786_alt_13841, glam_args)
                            __active_13786_alt_13841 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13775_new_13796, 0), ))
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_1c6a726f144b44ffbf61a126b4cfabe0(__D_reached_13775_new_13796, __D_bucket_13755_prev_13785, D, _lo_13773, _hi_13774, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _start_13754, __active_13786_alt_13841, finch_size(__D_reached_13775_new_13796, 0))
                        end
                    else
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_39e4cd4f2ef041f6baf7666cb1b3d1b1(D, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, finch_size(D, 0))
                        __active_13786_size_13846 = glam_size(_active_13786, 0)
                        ___D_reached_13775_new_13796_stored_13847 = glam_dimension_size(___D_reached_13775_new_13796_alt_13853, 0)
                        __active_13786_est_13848 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13786_use_dense_13845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_593fee1ef4d34be498f6db3698f080d7(___D_reached_13775_new_13796_stored_13847, __active_13786_size_13846, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_est_13848, __active_13786_use_dense_13845)
                        ___D_reached_13775_new_13796_stored_13847 = glam_release!(___D_reached_13775_new_13796_stored_13847, glam_args)
                        __active_13786_est_13848 = glam_release!(__active_13786_est_13848, glam_args)
                        __active_13786_size_13846 = glam_release!(__active_13786_size_13846, glam_args)
                        if __active_13786_use_dense_13845[]
                            __active_13786_nnz_count_13844 = glam_release!(__active_13786_nnz_count_13844, glam_args)
                            _active_13786 = glam_release!(_active_13786, glam_args)
                            _active_13786 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13775_new_13796_alt_13853, 0), ))
                            __active_13786_nnz_count_13844 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_nnz_count_13844, ) = kernel_0207b81e8a344f3cb78ae7455392b17e(___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, D, _lo_13773, _hi_13774, ___D_reached_13775_new_13796_in_dense_13855, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _start_13754, _active_13786, __active_13786_nnz_count_13844, finch_size(___D_reached_13775_new_13796_alt_13853, 0))
                            __active_13786_use_dense_13845 = glam_release!(__active_13786_use_dense_13845, glam_args)
                            __active_13786_stored_13849 = glam_nnz(_active_13786, __active_13786_nnz_count_13844, 0)
                            __active_13786_size_13850 = glam_size(_active_13786, 0)
                            __active_13786_use_dense_13845 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13786_to_sparse_13851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_to_sparse_13851, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_e6f3575e75d84e92b7cb507e7bbc78fe(__active_13786_stored_13849, __active_13786_size_13850, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_use_dense_13845, __active_13786_to_sparse_13851)
                            __active_13786_size_13850 = glam_release!(__active_13786_size_13850, glam_args)
                            __active_13786_stored_13849 = glam_release!(__active_13786_stored_13849, glam_args)
                            if __active_13786_to_sparse_13851[]
                                __active_13786_to_sparse_13851 = glam_release!(__active_13786_to_sparse_13851, glam_args)
                                __active_13786_alt_13841 = glam_release!(__active_13786_alt_13841, glam_args)
                                __active_13786_alt_13841 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13786, 0), ))
                                (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_02f932ba494347d8ad80772bb5195622(_active_13786, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_alt_13841, finch_size(_active_13786, 0))
                            else
                                __active_13786_to_sparse_13851 = glam_release!(__active_13786_to_sparse_13851, glam_args)
                            end
                        else
                            __active_13786_alt_13841 = glam_release!(__active_13786_alt_13841, glam_args)
                            __active_13786_alt_13841 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_13775_new_13796_alt_13853, 0), ))
                            (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_ab05036e462f4afd8a0ac250dc3e44e1(___D_reached_13775_new_13796_alt_13853, __D_bucket_13755_prev_13785, D, _lo_13773, _hi_13774, ___D_reached_13775_new_13796_in_dense_13855, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _start_13754, __active_13786_alt_13841, finch_size(___D_reached_13775_new_13796_alt_13853, 0))
                        end
                    end
                    __active_13786_in_dense_13843 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_in_dense_13843, __active_13786_use_dense_13845, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_12400ee0242142acb7d572892376de93(__active_13786_use_dense_13845, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_in_dense_13843)
                    if __active_13786_use_dense_13845[]
                        __active_13786_use_dense_13845 = glam_release!(__active_13786_use_dense_13845, glam_args)
                        _changed_13797 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_in_dense_13843, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _changed_13797, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_024b56f0b24e4cbca145d2bc665787af(_active_13786, D, _lo_13773, _hi_13774, __D_bucket_13755_prev_13785, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_in_dense_13843, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _start_13754, _changed_13797, finch_size(_active_13786, 0))
                    else
                        __active_13786_use_dense_13845 = glam_release!(__active_13786_use_dense_13845, glam_args)
                        _changed_13797 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_bucket_13755_prev_13785, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_in_dense_13843, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _changed_13797, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_d6ad41e209f94c8ea56965bc6231faaa(__active_13786_alt_13841, D, _lo_13773, _hi_13774, __D_bucket_13755_prev_13785, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_in_dense_13843, _G_H_13760, _G_L_13757, _active_13786, _bucket_13771, _delta_13753, _start_13754, _changed_13797, finch_size(__active_13786_alt_13841, 0))
                    end
                end
                _changed_13797 = glam_release!(_changed_13797, glam_args)
                __active_13786_in_alt_13852 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, __active_13786_in_alt_13852, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_e45ca607ee3e4cb1ba8dc68367c3a963(__active_13786_in_dense_13843, ___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_dense_13855, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __active_13786_in_alt_13852)
                __D_bucket_13755_prev_13785 = glam_release!(__D_bucket_13755_prev_13785, glam_args)
                __active_13786_in_dense_13843 = glam_release!(__active_13786_in_dense_13843, glam_args)
                __active_13786_nnz_count_13844 = glam_release!(__active_13786_nnz_count_13844, glam_args)
                _active_13786 = glam_release!(_active_13786, glam_args)
                if __active_13786_in_alt_13852[]
                    __active_13786_in_alt_13852 = glam_release!(__active_13786_in_alt_13852, glam_args)
                else
                    __active_13786_in_alt_13852 = glam_release!(__active_13786_in_alt_13852, glam_args)
                end
                ___D_reached_13775_new_13796_in_alt_13875 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13775_new_13796_alt_13853, ___D_reached_13775_new_13796_in_alt_13875, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ) = kernel_5164d167c53449da8eb9a3a2fd4a5de9(___D_reached_13775_new_13796_in_dense_13855, ___D_reached_13775_new_13796_alt_13853, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_in_alt_13875)
                ___D_reached_13775_new_13796_in_dense_13855 = glam_release!(___D_reached_13775_new_13796_in_dense_13855, glam_args)
                if ___D_reached_13775_new_13796_in_alt_13875[]
                    ___D_reached_13775_new_13796_in_alt_13875 = glam_release!(___D_reached_13775_new_13796_in_alt_13875, glam_args)
                    ___D_reached_13775_new_13796_nnz_count_13856 = glam_release!(___D_reached_13775_new_13796_nnz_count_13856, glam_args)
                    __D_reached_13775_new_13796 = glam_release!(__D_reached_13775_new_13796, glam_args)
                    __D_reached_13775_new_13796 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13775_new_13796_alt_13853, 0), ))
                    ___D_reached_13775_new_13796_nnz_count_13856 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (___D_reached_13775_new_13796_alt_13853, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, ___D_reached_13775_new_13796_nnz_count_13856, ) = kernel_e41308e445fc462abb544ee35ae376ee(___D_reached_13775_new_13796_alt_13853, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _bucket_13771, _delta_13753, _hi_13774, _lo_13773, _start_13754, D, __D_reached_13775_new_13796, ___D_reached_13775_new_13796_nnz_count_13856, finch_size(___D_reached_13775_new_13796_alt_13853, 0))
                else
                    ___D_reached_13775_new_13796_in_alt_13875 = glam_release!(___D_reached_13775_new_13796_in_alt_13875, glam_args)
                end
                _D_bucket_13755 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_13777 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_13772 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13779 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13775_new_13796_alt_13853, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_H_13760, _G_L_13757, _bucket_13771, _condition_13779, _delta_13753, _start_13754, D, ) = kernel_a254a5a1b5d14e9690608c6f05292aa2(D, _lo_13773, _hi_13774, _G_H_13760, _bucket_13771, _start_13754, _delta_13753, ___D_reached_13775_new_13796_alt_13853, __D_reached_13775_new_13796, __G_L_13757_stored_13861, __G_L_13757_stored_13870, __active_13786_alt_13841, _G_L_13757, _D_bucket_13755, _D_reached_heavy_13777, _remaining_13772, _condition_13779, finch_size(D, 0))
                _D_bucket_13755 = glam_release!(_D_bucket_13755, glam_args)
                _D_reached_heavy_13777 = glam_release!(_D_reached_heavy_13777, glam_args)
                _hi_13774 = glam_release!(_hi_13774, glam_args)
                _lo_13773 = glam_release!(_lo_13773, glam_args)
                _remaining_13772 = glam_release!(_remaining_13772, glam_args)
            end
            _condition_13779 = glam_release!(_condition_13779, glam_args)
            ___D_reached_13775_new_13796_alt_13853 = glam_release!(___D_reached_13775_new_13796_alt_13853, glam_args)
            ___D_reached_13775_new_13796_nnz_count_13856 = glam_release!(___D_reached_13775_new_13796_nnz_count_13856, glam_args)
            __D_reached_13775_new_13796 = glam_release!(__D_reached_13775_new_13796, glam_args)
            __G_L_13757_stored_13861 = glam_release!(__G_L_13757_stored_13861, glam_args)
            __G_L_13757_stored_13870 = glam_release!(__G_L_13757_stored_13870, glam_args)
            __active_13786_alt_13841 = glam_release!(__active_13786_alt_13841, glam_args)
            _G_H_13760 = glam_release!(_G_H_13760, glam_args)
            _G_L_13757 = glam_release!(_G_L_13757, glam_args)
            _bucket_13771 = glam_release!(_bucket_13771, glam_args)
            _delta_13753 = glam_release!(_delta_13753, glam_args)
            _start_13754 = glam_release!(_start_13754, glam_args)
        end
    else
        _condition_13782 = glam_release!(_condition_13782, glam_args)
        _active_13790 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _D_prev_13789 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        __active_13790_nnz_count_13879 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_D_prev_13789, _active_13790, D, D_new, G, __active_13790_nnz_count_13879, ) = kernel_edf9d0e9b3f8404492642cd21a6c5e79(D, D_new, G, _active_13790, _D_prev_13789, __active_13790_nnz_count_13879, finch_size(D, 0))
        _init_arg_13805 = glam_size(D_new, 0)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_13801 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13805[]))), Int(_init_arg_13805[])))
        _init_arg_13805 = glam_release!(_init_arg_13805, glam_args)
        __D_new_new_13801_nnz_count_13892 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_13802 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_new_new_13801, _D_prev_13789, _active_13790, _changed_13802, D, G, ) = kernel_86e6fe7ad7ee45f3a4a08445d1b667d5(_D_new_new_13801, _D_prev_13789, _active_13790, D, G, _changed_13802)
        _init_arg_13877 = glam_size(_active_13790, 0)
        __active_13790_alt_13876 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13877[]))), Int(_init_arg_13877[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13877[])), Finch.PlusOneVector(Int64[])))
        _init_arg_13877 = glam_release!(_init_arg_13877, glam_args)
        __active_13790_in_dense_13878 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_13790_alt_13876, __active_13790_in_dense_13878, _D_new_new_13801, _D_prev_13789, _active_13790, _changed_13802, D, G, ) = kernel_d2c76ddcf8324ac081bf2b3228be99f0(__active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _active_13790, _changed_13802, D, G, __active_13790_in_dense_13878)
        _init_arg_13890 = glam_size(_D_new_new_13801, 0)
        __D_new_new_13801_alt_13889 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13890[]))), Int(_init_arg_13890[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13890[])), Finch.PlusOneVector(Int64[])))
        _init_arg_13890 = glam_release!(_init_arg_13890, glam_args)
        __D_new_new_13801_in_dense_13891 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_in_dense_13878, _D_new_new_13801, _D_prev_13789, _active_13790, _changed_13802, D, G, ) = kernel_8aad0db6d6e14f369daffca1790a3da7(__D_new_new_13801_alt_13889, __active_13790_alt_13876, __active_13790_in_dense_13878, _D_new_new_13801, _D_prev_13789, _active_13790, _changed_13802, D, G, __D_new_new_13801_in_dense_13891)
        _G_stored_13897 = glam_dimension_size(G, 1)
        _G_stored_13906 = glam_dimension_size(G, 1)
        while _changed_13802[]
            _changed_13802 = glam_release!(_changed_13802, glam_args)
            __D_new_new_13801_in_dense_13891 = glam_release!(__D_new_new_13801_in_dense_13891, glam_args)
            if __active_13790_in_dense_13878[]
                __active_13790_in_dense_13878 = glam_release!(__active_13790_in_dense_13878, glam_args)
                __D_new_new_13801_size_13894 = glam_size(_D_new_new_13801, 0)
                __active_13790_stored_13895 = glam_nnz(_active_13790, __active_13790_nnz_count_13879, 0)
                _G_size_13896 = glam_size(G, 0)
                __D_new_new_13801_est_13898 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_13801_use_dense_13893 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13801_alt_13889, __D_new_new_13801_use_dense_13893, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_ee257467625545c09aaf805da9997e0a(__active_13790_stored_13895, _G_size_13896, _G_stored_13897, __D_new_new_13801_size_13894, __D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_est_13898, __D_new_new_13801_use_dense_13893)
                __D_new_new_13801_est_13898 = glam_release!(__D_new_new_13801_est_13898, glam_args)
                __D_new_new_13801_size_13894 = glam_release!(__D_new_new_13801_size_13894, glam_args)
                __active_13790_stored_13895 = glam_release!(__active_13790_stored_13895, glam_args)
                _G_size_13896 = glam_release!(_G_size_13896, glam_args)
                if __D_new_new_13801_use_dense_13893[]
                    __D_new_new_13801_nnz_count_13892 = glam_release!(__D_new_new_13801_nnz_count_13892, glam_args)
                    _D_new_new_13801 = glam_release!(_D_new_new_13801, glam_args)
                    _D_new_new_13801 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_13801_nnz_count_13892 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_nnz_count_13892, ) = kernel_a9ee00f0ed764244a05dcfbe676c05a5(_active_13790, G, __D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_prev_13789, _G_stored_13897, _G_stored_13906, D, _D_new_new_13801, __D_new_new_13801_nnz_count_13892, finch_size(_active_13790, 0), finch_size(G, 1))
                    __D_new_new_13801_use_dense_13893 = glam_release!(__D_new_new_13801_use_dense_13893, glam_args)
                    __D_new_new_13801_stored_13899 = glam_nnz(_D_new_new_13801, __D_new_new_13801_nnz_count_13892, 0)
                    __D_new_new_13801_size_13900 = glam_size(_D_new_new_13801, 0)
                    __D_new_new_13801_use_dense_13893 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_13801_to_sparse_13901 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_to_sparse_13901, __D_new_new_13801_use_dense_13893, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_c3d0a88b9289441d9dfba6ca37578464(__D_new_new_13801_stored_13899, __D_new_new_13801_size_13900, __D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_use_dense_13893, __D_new_new_13801_to_sparse_13901)
                    __D_new_new_13801_size_13900 = glam_release!(__D_new_new_13801_size_13900, glam_args)
                    __D_new_new_13801_stored_13899 = glam_release!(__D_new_new_13801_stored_13899, glam_args)
                    if __D_new_new_13801_to_sparse_13901[]
                        __D_new_new_13801_to_sparse_13901 = glam_release!(__D_new_new_13801_to_sparse_13901, glam_args)
                        __D_new_new_13801_alt_13889 = glam_release!(__D_new_new_13801_alt_13889, glam_args)
                        __D_new_new_13801_alt_13889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13801, 0), ))
                        (__D_new_new_13801_alt_13889, __D_new_new_13801_use_dense_13893, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_741335dcd2a7490cad7a03a1ece4b773(_D_new_new_13801, __D_new_new_13801_use_dense_13893, __active_13790_alt_13876, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_alt_13889, finch_size(_D_new_new_13801, 0))
                    else
                        __D_new_new_13801_to_sparse_13901 = glam_release!(__D_new_new_13801_to_sparse_13901, glam_args)
                    end
                else
                    __D_new_new_13801_alt_13889 = glam_release!(__D_new_new_13801_alt_13889, glam_args)
                    __D_new_new_13801_alt_13889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_use_dense_13893, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_8c3cb7b33fcc42b8b4564db8fe9d8500(_active_13790, G, __D_new_new_13801_use_dense_13893, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, D, __D_new_new_13801_alt_13889, finch_size(_active_13790, 0), finch_size(G, 1))
                end
                __D_new_new_13801_in_dense_13891 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_7af954d5919a4c05aaf4756e340af4b2(__D_new_new_13801_use_dense_13893, __D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_in_dense_13891)
                __D_new_new_13801_use_dense_13893 = glam_release!(__D_new_new_13801_use_dense_13893, glam_args)
            else
                __active_13790_in_dense_13878 = glam_release!(__active_13790_in_dense_13878, glam_args)
                __D_new_new_13801_size_13903 = glam_size(_D_new_new_13801, 0)
                ___active_13790_alt_13876_stored_13904 = glam_dimension_size(__active_13790_alt_13876, 0)
                _G_size_13905 = glam_size(G, 0)
                __D_new_new_13801_est_13907 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_13801_use_dense_13902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13801_alt_13889, __D_new_new_13801_use_dense_13902, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_7e03afcfa30647ffb8c95373d40f0aef(___active_13790_alt_13876_stored_13904, _G_size_13905, _G_stored_13906, __D_new_new_13801_size_13903, __D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _active_13790, D, G, __D_new_new_13801_est_13907, __D_new_new_13801_use_dense_13902)
                ___active_13790_alt_13876_stored_13904 = glam_release!(___active_13790_alt_13876_stored_13904, glam_args)
                __D_new_new_13801_est_13907 = glam_release!(__D_new_new_13801_est_13907, glam_args)
                __D_new_new_13801_size_13903 = glam_release!(__D_new_new_13801_size_13903, glam_args)
                _G_size_13905 = glam_release!(_G_size_13905, glam_args)
                if __D_new_new_13801_use_dense_13902[]
                    __D_new_new_13801_nnz_count_13892 = glam_release!(__D_new_new_13801_nnz_count_13892, glam_args)
                    _D_new_new_13801 = glam_release!(_D_new_new_13801, glam_args)
                    _D_new_new_13801 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_13801_nnz_count_13892 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_nnz_count_13892, ) = kernel_443380320959440badb672644a13979e(__active_13790_alt_13876, G, __D_new_new_13801_alt_13889, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, _D_new_new_13801, __D_new_new_13801_nnz_count_13892, finch_size(__active_13790_alt_13876, 0), finch_size(G, 1))
                    __D_new_new_13801_use_dense_13902 = glam_release!(__D_new_new_13801_use_dense_13902, glam_args)
                    __D_new_new_13801_stored_13908 = glam_nnz(_D_new_new_13801, __D_new_new_13801_nnz_count_13892, 0)
                    __D_new_new_13801_size_13909 = glam_size(_D_new_new_13801, 0)
                    __D_new_new_13801_use_dense_13902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_13801_to_sparse_13910 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_to_sparse_13910, __D_new_new_13801_use_dense_13902, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_c3d0a88b9289441d9dfba6ca37578464(__D_new_new_13801_stored_13908, __D_new_new_13801_size_13909, __D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_use_dense_13902, __D_new_new_13801_to_sparse_13910)
                    __D_new_new_13801_size_13909 = glam_release!(__D_new_new_13801_size_13909, glam_args)
                    __D_new_new_13801_stored_13908 = glam_release!(__D_new_new_13801_stored_13908, glam_args)
                    if __D_new_new_13801_to_sparse_13910[]
                        __D_new_new_13801_to_sparse_13910 = glam_release!(__D_new_new_13801_to_sparse_13910, glam_args)
                        __D_new_new_13801_alt_13889 = glam_release!(__D_new_new_13801_alt_13889, glam_args)
                        __D_new_new_13801_alt_13889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13801, 0), ))
                        (__D_new_new_13801_alt_13889, __D_new_new_13801_use_dense_13902, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_741335dcd2a7490cad7a03a1ece4b773(_D_new_new_13801, __D_new_new_13801_use_dense_13902, __active_13790_alt_13876, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_alt_13889, finch_size(_D_new_new_13801, 0))
                    else
                        __D_new_new_13801_to_sparse_13910 = glam_release!(__D_new_new_13801_to_sparse_13910, glam_args)
                    end
                else
                    __D_new_new_13801_alt_13889 = glam_release!(__D_new_new_13801_alt_13889, glam_args)
                    __D_new_new_13801_alt_13889 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_use_dense_13902, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_b85990804f234b5cb79f49a9bfcba137(__active_13790_alt_13876, G, __D_new_new_13801_use_dense_13902, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, __D_new_new_13801_alt_13889, finch_size(__active_13790_alt_13876, 0), finch_size(G, 1))
                end
                __D_new_new_13801_in_dense_13891 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_7af954d5919a4c05aaf4756e340af4b2(__D_new_new_13801_use_dense_13902, __D_new_new_13801_alt_13889, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __D_new_new_13801_in_dense_13891)
                __D_new_new_13801_use_dense_13902 = glam_release!(__D_new_new_13801_use_dense_13902, glam_args)
            end
            if __D_new_new_13801_in_dense_13891[]
                (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_68b1f5ab62e449988c64f758cc970ea1(D, _D_new_new_13801, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, G, finch_size(D, 0))
                __active_13790_size_13881 = glam_size(_active_13790, 0)
                _D_stored_13882 = glam_dimension_size(D, 0)
                __D_new_new_13801_stored_13883 = glam_nnz(_D_new_new_13801, __D_new_new_13801_nnz_count_13892, 0)
                __active_13790_est_13884 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13790_use_dense_13880 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_585ecb5d19b14841be3eb32ecf21852c(_D_stored_13882, __D_new_new_13801_stored_13883, __active_13790_size_13881, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __active_13790_est_13884, __active_13790_use_dense_13880)
                __D_new_new_13801_stored_13883 = glam_release!(__D_new_new_13801_stored_13883, glam_args)
                __active_13790_est_13884 = glam_release!(__active_13790_est_13884, glam_args)
                __active_13790_size_13881 = glam_release!(__active_13790_size_13881, glam_args)
                _D_stored_13882 = glam_release!(_D_stored_13882, glam_args)
                if __active_13790_use_dense_13880[]
                    __active_13790_nnz_count_13879 = glam_release!(__active_13790_nnz_count_13879, glam_args)
                    _active_13790 = glam_release!(_active_13790, glam_args)
                    _active_13790 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_new_new_13801, 0), ))
                    __active_13790_nnz_count_13879 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __active_13790_nnz_count_13879, ) = kernel_02c8b64b016f4e9aafc7f3effef3ff74(_D_new_new_13801, _D_prev_13789, D, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _G_stored_13897, _G_stored_13906, G, _active_13790, __active_13790_nnz_count_13879, finch_size(_D_new_new_13801, 0))
                    __active_13790_use_dense_13880 = glam_release!(__active_13790_use_dense_13880, glam_args)
                    __active_13790_stored_13885 = glam_nnz(_active_13790, __active_13790_nnz_count_13879, 0)
                    __active_13790_size_13886 = glam_size(_active_13790, 0)
                    __active_13790_use_dense_13880 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13790_to_sparse_13887 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_to_sparse_13887, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_ac37dce2c77048c8ad1a526c96454452(__active_13790_stored_13885, __active_13790_size_13886, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __active_13790_use_dense_13880, __active_13790_to_sparse_13887)
                    __active_13790_size_13886 = glam_release!(__active_13790_size_13886, glam_args)
                    __active_13790_stored_13885 = glam_release!(__active_13790_stored_13885, glam_args)
                    if __active_13790_to_sparse_13887[]
                        __active_13790_to_sparse_13887 = glam_release!(__active_13790_to_sparse_13887, glam_args)
                        __active_13790_alt_13876 = glam_release!(__active_13790_alt_13876, glam_args)
                        __active_13790_alt_13876 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13790, 0), ))
                        (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_c05d8ab14dd248c3b8fb9e7c976d00bf(_active_13790, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, D, G, __active_13790_alt_13876, finch_size(_active_13790, 0))
                    else
                        __active_13790_to_sparse_13887 = glam_release!(__active_13790_to_sparse_13887, glam_args)
                    end
                else
                    __active_13790_alt_13876 = glam_release!(__active_13790_alt_13876, glam_args)
                    __active_13790_alt_13876 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13801, 0), ))
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_351d9843e1594943a0e567633ce49560(_D_new_new_13801, _D_prev_13789, D, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_use_dense_13880, _G_stored_13897, _G_stored_13906, _active_13790, G, __active_13790_alt_13876, finch_size(_D_new_new_13801, 0))
                end
            else
                (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_e0a45929105d42c3a1175fea6c9454e1(D, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, G, finch_size(D, 0))
                __active_13790_size_13881 = glam_size(_active_13790, 0)
                _D_stored_13882 = glam_dimension_size(D, 0)
                __D_new_new_13801_stored_13883 = glam_dimension_size(__D_new_new_13801_alt_13889, 0)
                __active_13790_est_13884 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13790_use_dense_13880 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_585ecb5d19b14841be3eb32ecf21852c(_D_stored_13882, __D_new_new_13801_stored_13883, __active_13790_size_13881, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __active_13790_est_13884, __active_13790_use_dense_13880)
                __D_new_new_13801_stored_13883 = glam_release!(__D_new_new_13801_stored_13883, glam_args)
                __active_13790_est_13884 = glam_release!(__active_13790_est_13884, glam_args)
                __active_13790_size_13881 = glam_release!(__active_13790_size_13881, glam_args)
                _D_stored_13882 = glam_release!(_D_stored_13882, glam_args)
                if __active_13790_use_dense_13880[]
                    __active_13790_nnz_count_13879 = glam_release!(__active_13790_nnz_count_13879, glam_args)
                    _active_13790 = glam_release!(_active_13790, glam_args)
                    _active_13790 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_new_new_13801_alt_13889, 0), ))
                    __active_13790_nnz_count_13879 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __active_13790_nnz_count_13879, ) = kernel_5cf13c1438854662aa09f68386a4d9d0(__D_new_new_13801_alt_13889, _D_prev_13789, D, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _G_stored_13897, _G_stored_13906, G, _active_13790, __active_13790_nnz_count_13879, finch_size(__D_new_new_13801_alt_13889, 0))
                    __active_13790_use_dense_13880 = glam_release!(__active_13790_use_dense_13880, glam_args)
                    __active_13790_stored_13885 = glam_nnz(_active_13790, __active_13790_nnz_count_13879, 0)
                    __active_13790_size_13886 = glam_size(_active_13790, 0)
                    __active_13790_use_dense_13880 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13790_to_sparse_13887 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_to_sparse_13887, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_ac37dce2c77048c8ad1a526c96454452(__active_13790_stored_13885, __active_13790_size_13886, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __active_13790_use_dense_13880, __active_13790_to_sparse_13887)
                    __active_13790_size_13886 = glam_release!(__active_13790_size_13886, glam_args)
                    __active_13790_stored_13885 = glam_release!(__active_13790_stored_13885, glam_args)
                    if __active_13790_to_sparse_13887[]
                        __active_13790_to_sparse_13887 = glam_release!(__active_13790_to_sparse_13887, glam_args)
                        __active_13790_alt_13876 = glam_release!(__active_13790_alt_13876, glam_args)
                        __active_13790_alt_13876 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13790, 0), ))
                        (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_c05d8ab14dd248c3b8fb9e7c976d00bf(_active_13790, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, D, G, __active_13790_alt_13876, finch_size(_active_13790, 0))
                    else
                        __active_13790_to_sparse_13887 = glam_release!(__active_13790_to_sparse_13887, glam_args)
                    end
                else
                    __active_13790_alt_13876 = glam_release!(__active_13790_alt_13876, glam_args)
                    __active_13790_alt_13876 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_13801_alt_13889, 0), ))
                    (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_186e0d1967c74b44b218af0aace625ff(__D_new_new_13801_alt_13889, _D_prev_13789, D, __D_new_new_13801_in_dense_13891, __active_13790_use_dense_13880, _D_new_new_13801, _G_stored_13897, _G_stored_13906, _active_13790, G, __active_13790_alt_13876, finch_size(__D_new_new_13801_alt_13889, 0))
                end
            end
            __active_13790_in_dense_13878 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_in_dense_13878, __active_13790_use_dense_13880, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, ) = kernel_a77856f88e874705a3d409a219406c49(__active_13790_use_dense_13880, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, D, G, __active_13790_in_dense_13878)
            if __active_13790_use_dense_13880[]
                __active_13790_use_dense_13880 = glam_release!(__active_13790_use_dense_13880, glam_args)
                _changed_13802 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_in_dense_13878, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, _changed_13802, D, G, ) = kernel_9d9b64fde6cb4bd5a15596883bfc5705(_active_13790, D, _D_prev_13789, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_in_dense_13878, _D_new_new_13801, _G_stored_13897, _G_stored_13906, G, _changed_13802, finch_size(_active_13790, 0))
            else
                __active_13790_use_dense_13880 = glam_release!(__active_13790_use_dense_13880, glam_args)
                _changed_13802 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_alt_13876, __active_13790_in_dense_13878, _D_new_new_13801, _D_prev_13789, _G_stored_13897, _G_stored_13906, _active_13790, _changed_13802, D, G, ) = kernel_ee55fdc514ba4668998d6fdc282c6b11(__active_13790_alt_13876, D, _D_prev_13789, __D_new_new_13801_alt_13889, __D_new_new_13801_in_dense_13891, __active_13790_in_dense_13878, _D_new_new_13801, _G_stored_13897, _G_stored_13906, _active_13790, G, _changed_13802, finch_size(__active_13790_alt_13876, 0))
            end
        end
        _changed_13802 = glam_release!(_changed_13802, glam_args)
        __active_13790_in_alt_13888 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13801_in_dense_13891, __active_13790_in_alt_13888, D, ) = kernel_927b635ace0041b7aaa326461cd06942(__active_13790_in_dense_13878, __D_new_new_13801_in_dense_13891, D, __active_13790_in_alt_13888)
        __D_new_new_13801_alt_13889 = glam_release!(__D_new_new_13801_alt_13889, glam_args)
        __D_new_new_13801_nnz_count_13892 = glam_release!(__D_new_new_13801_nnz_count_13892, glam_args)
        __active_13790_alt_13876 = glam_release!(__active_13790_alt_13876, glam_args)
        __active_13790_in_dense_13878 = glam_release!(__active_13790_in_dense_13878, glam_args)
        __active_13790_nnz_count_13879 = glam_release!(__active_13790_nnz_count_13879, glam_args)
        _D_new_new_13801 = glam_release!(_D_new_new_13801, glam_args)
        _D_prev_13789 = glam_release!(_D_prev_13789, glam_args)
        _G_stored_13897 = glam_release!(_G_stored_13897, glam_args)
        _G_stored_13906 = glam_release!(_G_stored_13906, glam_args)
        _active_13790 = glam_release!(_active_13790, glam_args)
        if __active_13790_in_alt_13888[]
            __active_13790_in_alt_13888 = glam_release!(__active_13790_in_alt_13888, glam_args)
        else
            __active_13790_in_alt_13888 = glam_release!(__active_13790_in_alt_13888, glam_args)
        end
        __D_new_new_13801_in_alt_13911 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13801_in_alt_13911, D, ) = kernel_b8c54f2987a44f59bb8f85f029d197e2(__D_new_new_13801_in_dense_13891, D, __D_new_new_13801_in_alt_13911)
        __D_new_new_13801_in_dense_13891 = glam_release!(__D_new_new_13801_in_dense_13891, glam_args)
        if __D_new_new_13801_in_alt_13911[]
            __D_new_new_13801_in_alt_13911 = glam_release!(__D_new_new_13801_in_alt_13911, glam_args)
        else
            __D_new_new_13801_in_alt_13911 = glam_release!(__D_new_new_13801_in_alt_13911, glam_args)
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
