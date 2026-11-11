module Glam_kcore_all

using Finch

const GLAM_ARG_NAMES = ("G", )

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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#30276 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30276, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_bb3c0ff7d9a04980bc6b072f4e84e762_scalars(v0,v1)
        v1[] := finch_size(v0,0)
        return v1,v0
    end
end)

function kernel_bb3c0ff7d9a04980bc6b072f4e84e762(v0, v1)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_results = kernel_bb3c0ff7d9a04980bc6b072f4e84e762_scalars(v0, glam_s_v1)
    glam_scalar_store!(v1, glam_s_v1)
    return map(x -> x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #init_arg#30278 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#30278, G, frontier
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_b7f5d2b0f0f4439f9cc5b2e3cd3bb266_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_b7f5d2b0f0f4439f9cc5b2e3cd3bb266(v0, v1, v2)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_b7f5d2b0f0f4439f9cc5b2e3cd3bb266_scalars(v0, v1, glam_s_v2)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), k :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30280 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_nnz_count#30297 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #condition#30280, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#30297
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_cfbd7962a6c24741a8358ba01460f68f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v3 .= 0
        for v15 = 1:v9
            for v16 = 1:v10
                v3[v15] += v0[v16,v15]
            end
        end
        v4 .= false
        v8 .= 0
        for v17 = 1:v9
            let v18 = v3[v17]
                v4[v17] <<Finch.initwrite(false)>>= (v18 > 0)
                v8[] += !isequal((v18 > 0),false)
            end
        end
        v5 .= 0
        for v19 = 1:v9
            v5[] += v4[v19]
        end
        v6[] := 0
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v5[] > 0)
        return v7,v0,v1,v3,v2,v6,v4,v5,v8
    end
end)

function kernel_cfbd7962a6c24741a8358ba01460f68f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_cfbd7962a6c24741a8358ba01460f68f_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#30280 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30295 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #condition#30280, #init_arg#30295, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_bec32bb270324ac5a3af35ea73b9c51d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := finch_size(v0,0)
        return v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v0,v10
    end
end)

function kernel_bec32bb270324ac5a3af35ea73b9c51d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_bec32bb270324ac5a3af35ea73b9c51d_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #condition#30280 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#30309 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #condition#30280, #init_arg#30309, #remaining_alt#30294, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_1231044bd575400a8fa67ef1c83590c3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := finch_size(v0,0)
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_1231044bd575400a8fa67ef1c83590c3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_1231044bd575400a8fa67ef1c83590c3_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: k :: FiberTensorFType(ElementLevelFType(fv=0)), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30281 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #condition#30281, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_63a72e1b5cf04e55bb55473cdfa86a88_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v0[] += 1
        v11 .= false
        for v26 = 1:v16
            let v27 = v1[v26]
                if !isequal(isequal(v27,v0[]),false)
                    v11[v26] <<Finch.initwrite(false)>>= isequal(v27,v0[])
                end
            end
        end
        v12 .= 0
        for v28 = 1:v16
            v12[] += v11[v28]
        end
        for v29 = 1:v17
            if v2[v29]
                v3[v29] := v0[]
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v14[] := true
        v15[] := false
        return v4,v5,v6,v13,v7,v15,v8,v14,v9,v3,v1,v11,v12,v0,v2,v10
    end
end)

function kernel_63a72e1b5cf04e55bb55473cdfa86a88(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_63a72e1b5cf04e55bb55473cdfa86a88_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_count#30272 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_630e7c579fd34752b4f0d7049600bfe7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := (v0[] - v1[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_630e7c579fd34752b4f0d7049600bfe7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_630e7c579fd34752b4f0d7049600bfe7_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #remaining_stored#30299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#30300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a8c1524da0c84ef3b449ae0d8604ac4e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min(v0[],max(finch_size(v1,0),1)),finch_size(v2,0))
        v15[] := (v14[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v1,v6,v7,v15,v8,v9,v10,v11,v12,v2,v13
    end
end)

function kernel_a8c1524da0c84ef3b449ae0d8604ac4e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_a8c1524da0c84ef3b449ae0d8604ac4e_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#30297 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_delta#30639 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#30297
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_7933cf2e68e74b1baefdbf8e660c9825_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += Finch.and(v0[v25],v1[v25])
        end
        v13[] += -(v14[])
        for v26 = 1:v15
            v0[v26] &= !(v1[v26])
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13
    end
end)

function kernel_7933cf2e68e74b1baefdbf8e660c9825(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_7933cf2e68e74b1baefdbf8e660c9825_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: #remaining_stored#30301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#30302 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_to_sparse#30302, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c8d769963aee43269b4fd289a48ff86e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * finch_size(v1,0)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v4,v5,v6,v7,v15,v14,v8,v9,v10,v11,v12,v1,v13
    end
end)

function kernel_c8d769963aee43269b4fd289a48ff86e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_c8d769963aee43269b4fd289a48ff86e_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_c991c64e34be4031887b2fe529a18133_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v13[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v1,v2,v3,v4,v5,v13,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

function kernel_c991c64e34be4031887b2fe529a18133(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_c991c64e34be4031887b2fe529a18133_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 11
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_02f22350dd2d42cbb18d49bcae69b061_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(Finch.and(v26,!(v25)),false)
                        v13[v24] <<Finch.initwrite(false)>>= Finch.and(v26,!(v25))
                    end
                end
            end
        end
        return v2,v3,v4,v1,v5,v13,v6,v7,v8,v9,v10,v11,v0,v12
    end
end)

function kernel_02f22350dd2d42cbb18d49bcae69b061(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_02f22350dd2d42cbb18d49bcae69b061_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 12
# arguments: ##remaining_alt#30294_stored#30303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#30304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_a8c1524da0c84ef3b449ae0d8604ac4e

# block kernel 13
# arguments: #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#30297 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#30297
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_6e74a07a92014db58d4bc8b13d4bb5ad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v13 .= 0
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    v12[v24] <<Finch.initwrite(false)>>= Finch.and(v26,!(v25))
                    v13[] += !isequal(Finch.and(v26,!(v25)),false)
                end
            end
        end
        return v2,v3,v4,v1,v5,v0,v6,v7,v8,v9,v10,v12,v11,v13
    end
end)

function kernel_6e74a07a92014db58d4bc8b13d4bb5ad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_6e74a07a92014db58d4bc8b13d4bb5ad_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 14
# arguments: #remaining_stored#30305 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#30306 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_to_sparse#30306, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_c8d769963aee43269b4fd289a48ff86e

# block kernel 15
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_c991c64e34be4031887b2fe529a18133

# block kernel 16
# arguments: #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_8faf888c8273479f921eb7add4274ef3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v24 = 1:v14
            v0[v24] &= !(v1[v24])
        end
        return v2,v3,v4,v1,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_8faf888c8273479f921eb7add4274ef3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_8faf888c8273479f921eb7add4274ef3_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 17
# arguments: #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fa99116cb5744e4ba0fe261ee5d540a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v14,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_fa99116cb5744e4ba0fe261ee5d540a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_fa99116cb5744e4ba0fe261ee5d540a3_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: #remaining_stored#30299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#30322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#30300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6d6eb8790fb44ac3bea61911e819c019_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(min(v0[],max((finch_size(v1,0) - v2[]),1)),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v1,v13,v3,v14
    end
end)

function kernel_6d6eb8790fb44ac3bea61911e819c019(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_6d6eb8790fb44ac3bea61911e819c019_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_count#30297 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_nnz_delta#31087 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#30297
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_64cea2dfb6ec4757bd3bf3f35f6be950_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += Finch.and(v0[v25],v1[v25])
        end
        v13[] += -(v14[])
        for v26 = 1:v15
            v0[v26] &= !(v1[v26])
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v0,v12,v13
    end
end)

function kernel_64cea2dfb6ec4757bd3bf3f35f6be950(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_64cea2dfb6ec4757bd3bf3f35f6be950_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 20
# arguments: #remaining_stored#30301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#30302 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_to_sparse#30302, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_c8d769963aee43269b4fd289a48ff86e

# block kernel 21
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_c991c64e34be4031887b2fe529a18133

# block kernel 22
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_1f30411414ab45f3b3003f06422cd879_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(Finch.and(v26,!(v25)),false)
                        v13[v24] <<Finch.initwrite(false)>>= Finch.and(v26,!(v25))
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v1,v11,v0,v12
    end
end)

function kernel_1f30411414ab45f3b3003f06422cd879(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_1f30411414ab45f3b3003f06422cd879_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: ##remaining_alt#30294_stored#30303 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #frontier_stored#30322 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_est#30304 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_6d6eb8790fb44ac3bea61911e819c019

# block kernel 24
# arguments: #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#30297 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, G, decomp, degree, frontier, k, remaining, remaining_count, #remaining_nnz_count#30297
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_5ab9e6c8d6c04fdc8dce9cacba12a636_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        v13 .= 0
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    v12[v24] <<Finch.initwrite(false)>>= Finch.and(v26,!(v25))
                    v13[] += !isequal(Finch.and(v26,!(v25)),false)
                end
            end
        end
        return v2,v3,v4,v5,v6,v0,v7,v8,v9,v1,v10,v12,v11,v13
    end
end)

function kernel_5ab9e6c8d6c04fdc8dce9cacba12a636(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_5ab9e6c8d6c04fdc8dce9cacba12a636_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 25
# arguments: #remaining_stored#30305 :: FiberTensorFType(ElementLevelFType(fv=0.0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_to_sparse#30306 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_to_sparse#30306, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_c8d769963aee43269b4fd289a48ff86e

# block kernel 26
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_c991c64e34be4031887b2fe529a18133

# block kernel 27
# arguments: #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_b78e15d2fba44761963c68b0d60d5e49_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        for v24 = 1:v14
            v0[v24] &= !(v1[v24])
        end
        return v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v1,v11,v12,v13
    end
end)

function kernel_b78e15d2fba44761963c68b0d60d5e49(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_b78e15d2fba44761963c68b0d60d5e49_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 28
# arguments: #remaining_use_dense#30298 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, #remaining_use_dense#30298, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_fa99116cb5744e4ba0fe261ee5d540a3

# block kernel 29
# arguments: #frontier_stored#30287 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_stored#30289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#30291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30293 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #push_pull_condition#30293, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3967bb36a8e94ce7916daa447f126f8b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16[] := (max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],v3[]),1))
        v17[] := (max(min(finch_size(v4,0),v3[]),1) * max(min(v0[],v5[]),1))
        v18[] := (v16[] <= v17[])
        return v5,v4,v2,v6,v7,v18,v8,v9,v1,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_3967bb36a8e94ce7916daa447f126f8b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_3967bb36a8e94ce7916daa447f126f8b_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_5402ba5fadd241feb25a034b527cecdc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v13[v27] += Finch.and(Finch.and(v26,v1[v27,v25]),v2[v27])
                    end
                end
            end
        end
        return v3,v4,v5,v0,v6,v7,v1,v8,v9,v13,v10,v11,v2,v12
    end
end)

function kernel_5402ba5fadd241feb25a034b527cecdc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_5402ba5fadd241feb25a034b527cecdc_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 31
# arguments: #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_ae796f5398e14e0da18c30fbd539a896_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            let v26 = v2[v25]
                if !isequal(v26,false)
                    for v27 = 1:v14
                        v13[v25] += Finch.and(Finch.and(v0[v27],v1[v27,v25]),v26)
                    end
                end
            end
        end
        return v3,v1,v4,v0,v5,v6,v7,v8,v9,v13,v10,v11,v2,v12
    end
end)

function kernel_ae796f5398e14e0da18c30fbd539a896(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_ae796f5398e14e0da18c30fbd539a896_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 32
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_0142cf2f343347e18e1af24a385e1e67_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v13[v27] += Finch.and(Finch.and(v26,v1[v27,v25]),v2[v27])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v1,v9,v10,v13,v0,v11,v2,v12
    end
end)

function kernel_0142cf2f343347e18e1af24a385e1e67(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_0142cf2f343347e18e1af24a385e1e67_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 33
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2f471d7ed7334a94a43bb0b6b4c3abaa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            let v26 = v2[v25]
                if !isequal(v26,false)
                    for v27 = 1:v14
                        v13[v25] += Finch.and(Finch.and(v0[Finch.follow(v27)],v1[v27,v25]),v26)
                    end
                end
            end
        end
        return v3,v1,v4,v5,v6,v7,v8,v9,v10,v13,v0,v11,v2,v12
    end
end)

function kernel_2f471d7ed7334a94a43bb0b6b4c3abaa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_2f471d7ed7334a94a43bb0b6b4c3abaa_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 34
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#30273 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#30284 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, #semiring_operand#30284, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_d5cefd0eaa174013a51a974da744b99d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0
        for v29 = 1:v16
            v14[v29] <<Finch.initwrite(0)>>= ifelse(v0[v29],(v1[v29] - v2[v29]),0)
        end
        for v30 = 1:v16
            v15[v30] := (v14[v30] <= v3[])
        end
        return v4,v5,v6,v7,v8,v9,v15,v10,v11,v14,v12,v3,v0,v13
    end
end)

function kernel_d5cefd0eaa174013a51a974da744b99d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_d5cefd0eaa174013a51a974da744b99d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 35
# arguments: #semiring_operand#30284 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), #remaining_stored#30313 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#30314 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30312 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_use_dense#30312, #remaining_alt#30294, #remaining_in_dense#30296, #semiring_operand#30284, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_da4cd1895b4849609d6c5ad9cdca0a23_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(max(min(finch_size(v0,0),v1[]),1),finch_size(v2,0))
        v16[] := (v15[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v2,v16,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_da4cd1895b4849609d6c5ad9cdca0a23(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_da4cd1895b4849609d6c5ad9cdca0a23_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 36
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#30284 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#30308_nnz_count#30311 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count, ##frontier_alt#30308_nnz_count#30311
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_276576b019df46ff91fb20ffce892fa2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        v14 .= 0
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    v13[v26] <<Finch.initwrite(false)>>= Finch.and(v28,v27)
                    v14[] += !isequal(Finch.and(v28,v27),false)
                end
            end
        end
        return v2,v3,v4,v13,v5,v6,v7,v8,v9,v10,v11,v0,v12,v14
    end
end)

function kernel_276576b019df46ff91fb20ffce892fa2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_276576b019df46ff91fb20ffce892fa2_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 37
# arguments: ##frontier_alt#30308_stored#30315 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#30312 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30316 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_to_sparse#30316, #frontier_use_dense#30312, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fd543af08a5b46cda8b465a8c98542a8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * finch_size(v1,0)))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v4,v1,v15,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_fd543af08a5b46cda8b465a8c98542a8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_fd543af08a5b46cda8b465a8c98542a8_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 38
# arguments: #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30312 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_use_dense#30312, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_f0c1de12f7894d5a81607a05da2f105a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v13[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v13,v10,v11,v12
    end
end)

function kernel_f0c1de12f7894d5a81607a05da2f105a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_f0c1de12f7894d5a81607a05da2f105a_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 39
# arguments: remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #semiring_operand#30284 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#30312 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_use_dense#30312, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_4b7195fc9dd44424bdd577cc26cf5fdc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if !isequal(Finch.and(v28,v27),false)
                        v14[v26] <<Finch.initwrite(false)>>= Finch.and(v28,v27)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v14,v12,v0,v13
    end
end)

function kernel_4b7195fc9dd44424bdd577cc26cf5fdc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_4b7195fc9dd44424bdd577cc26cf5fdc_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 40
# arguments: #frontier_use_dense#30312 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_09ccc6f4366b40b79005a64d5e5aed63_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_09ccc6f4366b40b79005a64d5e5aed63(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_09ccc6f4366b40b79005a64d5e5aed63_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 41
# arguments: #frontier_stored#30287 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_stored#30289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #push_pull_cost#30291 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#30292 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#30293 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #push_pull_condition#30293, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_3967bb36a8e94ce7916daa447f126f8b

# block kernel 42
# arguments: #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_952b846fb9ef4e088cfa5a904073531a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v13[v27] += Finch.and(Finch.and(v26,v1[v27,v25]),v2[Finch.follow(v27)])
                    end
                end
            end
        end
        return v3,v4,v5,v0,v2,v6,v1,v7,v8,v13,v9,v10,v11,v12
    end
end)

function kernel_952b846fb9ef4e088cfa5a904073531a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_952b846fb9ef4e088cfa5a904073531a_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 43
# arguments: #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_07b178375dab463284fe0bd5146543d2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            let v26 = v2[v25]
                if !isequal(v26,false)
                    for v27 = 1:v14
                        v13[v25] += Finch.and(Finch.and(v0[v27],v1[v27,v25]),v26)
                    end
                end
            end
        end
        return v3,v1,v4,v0,v2,v5,v6,v7,v8,v13,v9,v10,v11,v12
    end
end)

function kernel_07b178375dab463284fe0bd5146543d2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_07b178375dab463284fe0bd5146543d2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 44
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_9c0f3615e87346a6a489b69361f0f479_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                if !isequal(v26,false)
                    for v27 = 1:v16
                        v13[v27] += Finch.and(Finch.and(v26,v1[v27,v25]),v2[Finch.follow(v27)])
                    end
                end
            end
        end
        return v3,v4,v5,v6,v2,v7,v1,v8,v9,v13,v0,v10,v11,v12
    end
end)

function kernel_9c0f3615e87346a6a489b69361f0f479(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_9c0f3615e87346a6a489b69361f0f479_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 45
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_12b3060cfb3f47a9a1a830fd77b21f63_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v25 = 1:v15
            let v26 = v2[v25]
                if !isequal(v26,false)
                    for v27 = 1:v14
                        v13[v25] += Finch.and(Finch.and(v0[Finch.follow(v27)],v1[v27,v25]),v26)
                    end
                end
            end
        end
        return v3,v1,v4,v5,v2,v6,v7,v8,v9,v13,v0,v10,v11,v12
    end
end)

function kernel_12b3060cfb3f47a9a1a830fd77b21f63(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_12b3060cfb3f47a9a1a830fd77b21f63_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 46
# arguments: #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), delta :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #degree#30273 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), #semiring_operand#30284 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, #semiring_operand#30284, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_f884af11f365431bbf42245d1a96522a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0
        for v29 = 1:v16
            v14[v29] <<Finch.initwrite(0)>>= ifelse(v0[v29],(v1[v29] - v2[v29]),0)
        end
        for v30 = 1:v16
            v15[v30] := (v14[v30] <= v3[])
        end
        return v4,v5,v6,v7,v0,v8,v15,v9,v10,v14,v11,v3,v12,v13
    end
end)

function kernel_f884af11f365431bbf42245d1a96522a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_f884af11f365431bbf42245d1a96522a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 47
# arguments: #semiring_operand#30284 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##remaining_alt#30294_stored#30318 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_est#30319 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30317 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_use_dense#30317, #remaining_alt#30294, #remaining_in_dense#30296, #semiring_operand#30284, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_da4cd1895b4849609d6c5ad9cdca0a23

# block kernel 48
# arguments: #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#30284 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##frontier_alt#30308_nnz_count#30311 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count, ##frontier_alt#30308_nnz_count#30311
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_483a8e9763e3479cb8d76616f089570f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        v14 .= 0
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    v13[v26] <<Finch.initwrite(false)>>= Finch.and(v28,v27)
                    v14[] += !isequal(Finch.and(v28,v27),false)
                end
            end
        end
        return v2,v3,v4,v13,v0,v5,v6,v7,v8,v9,v10,v11,v12,v14
    end
end)

function kernel_483a8e9763e3479cb8d76616f089570f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_483a8e9763e3479cb8d76616f089570f_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, glam_s_v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 49
# arguments: ##frontier_alt#30308_stored#30320 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_use_dense#30317 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30321 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_to_sparse#30321, #frontier_use_dense#30317, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_fd543af08a5b46cda8b465a8c98542a8

# block kernel 50
# arguments: #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30317 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_use_dense#30317, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_f0c1de12f7894d5a81607a05da2f105a

# block kernel 51
# arguments: #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #semiring_operand#30284 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=True))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_use_dense#30317 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_use_dense#30317, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Bool[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_eaea467b84f740a481d797ec066efa4a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if !isequal(Finch.and(v28,v27),false)
                        v14[v26] <<Finch.initwrite(false)>>= Finch.and(v28,v27)
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

function kernel_eaea467b84f740a481d797ec066efa4a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_eaea467b84f740a481d797ec066efa4a_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 52
# arguments: #frontier_use_dense#30317 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, k, remaining, remaining_count
# reuses kernel_09ccc6f4366b40b79005a64d5e5aed63

# block kernel 53
# arguments: #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_f82ed8f5144a4aa4aba049636b7d558b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += v0[v25]
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v14,v11,v12,v13
    end
end)

function kernel_f82ed8f5144a4aa4aba049636b7d558b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_f82ed8f5144a4aa4aba049636b7d558b_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 54
# arguments: frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), frontier_count :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_5aec9ac7a4f64198a2791dbb79983e5f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            v14[] += v0[v25]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v14,v11,v12,v13
    end
end)

function kernel_5aec9ac7a4f64198a2791dbb79983e5f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_5aec9ac7a4f64198a2791dbb79983e5f_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 55
# arguments: frontier_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), frontier :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30281 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #condition#30281, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_dense#30296, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e193144f48974fbc8f730e2742c45d00_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v0,v12,v13,v14
    end
end)

function kernel_e193144f48974fbc8f730e2742c45d00(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_e193144f48974fbc8f730e2742c45d00_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 56
# arguments: #remaining_in_dense#30296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining_in_alt#30307 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, #remaining_in_alt#30307, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_44222c881fa14ff48be90c19c0c68d05_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v13,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_44222c881fa14ff48be90c19c0c68d05(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_44222c881fa14ff48be90c19c0c68d05_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 57
# arguments: #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #frontier_in_dense#30310 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_nnz_count#30297 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #frontier_alt#30308, #frontier_in_dense#30310, #remaining_alt#30294, G, decomp, degree, k, remaining, remaining_count, #remaining_nnz_count#30297
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
    Finch.@finch_kernel function kernel_2299be932d364d7394283093d5bbf742_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        v12 .= 0
        for v22 = 1:v13
            let v23 = v0[v22]
                v11[v22] <<Finch.initwrite(false)>>= v23
                v12[] += !isequal(v23,false)
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v11,v10,v12
    end
end)

function kernel_2299be932d364d7394283093d5bbf742(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_results = kernel_2299be932d364d7394283093d5bbf742_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 58
# arguments: remaining_count :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#30286_stored#30290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#30286 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#30288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30308 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining_alt#30294 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), decomp :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), degree :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0))), k :: FiberTensorFType(ElementLevelFType(fv=0)), remaining :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #condition#30280 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#30286_stored#30290, #G_T#30286, #G_stored#30288, #condition#30280, #frontier_alt#30308, #remaining_alt#30294, G, decomp, degree, k, remaining, remaining_count
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fd8117166cc343c885d8bc4a1804cf69_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v0[] > 0)
        return v1,v2,v3,v11,v4,v5,v6,v7,v8,v9,v10,v0
    end
end)

function kernel_fd8117166cc343c885d8bc4a1804cf69(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_fd8117166cc343c885d8bc4a1804cf69_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, Vector{Int64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3(1)))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(true, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))

function kcore_all(G)
    local _init_arg_30276, frontier, _init_arg_30278, decomp, degree, remaining, remaining_count, k, _condition_30280, _remaining_nnz_count_30297, _G_T_30286, _G_stored_30288, __G_T_30286_stored_30290, _init_arg_30295, _remaining_alt_30294, _init_arg_30309, _frontier_alt_30308, __frontier_alt_30308_nnz_count_30311, frontier_count, _condition_30281, _remaining_in_dense_30296, _frontier_in_dense_30310, _remaining_count_30272, _remaining_stored_30299, _remaining_est_30300, _remaining_use_dense_30298, _remaining_nnz_delta_30639, _remaining_stored_30301, _remaining_to_sparse_30302, __remaining_alt_30294_stored_30303, _remaining_est_30304, _remaining_stored_30305, _remaining_to_sparse_30306, _frontier_stored_30287, _frontier_stored_30322, _remaining_nnz_delta_31087, _remaining_stored_30289, _push_pull_cost_30291, _push_pull_cost_30292, _push_pull_condition_30293, delta, _degree_30273, _semiring_operand_30284, _remaining_stored_30313, _frontier_est_30314, _frontier_use_dense_30312, __frontier_alt_30308_stored_30315, _frontier_to_sparse_30316, __remaining_alt_30294_stored_30318, _frontier_est_30319, _frontier_use_dense_30317, __frontier_alt_30308_stored_30320, _frontier_to_sparse_30321, _remaining_in_alt_30307
    glam_args = (G, )
    _init_arg_30276 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30276, G, ) = kernel_bb3c0ff7d9a04980bc6b072f4e84e762(G, _init_arg_30276)
    frontier = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30276[]))), Int(_init_arg_30276[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_30276[])), Finch.PlusOneVector(Int64[])))
    _init_arg_30276 = glam_release!(_init_arg_30276, glam_args)
    _init_arg_30278 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_30278, G, frontier, ) = kernel_b7f5d2b0f0f4439f9cc5b2e3cd3bb266(G, frontier, _init_arg_30278)
    decomp = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_30278[]))), Int(_init_arg_30278[])))
    _init_arg_30278 = glam_release!(_init_arg_30278, glam_args)
    degree = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 0), ))
    remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(G, 0), ))
    remaining_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    k = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_30280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    _remaining_nnz_count_30297 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_condition_30280, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_30297, ) = kernel_cfbd7962a6c24741a8358ba01460f68f(G, decomp, frontier, degree, remaining, remaining_count, k, _condition_30280, _remaining_nnz_count_30297, finch_size(G, 0), finch_size(G, 1))
    _G_T_30286 = glam_transpose(G, (1, 0,))
    _G_stored_30288 = glam_dimension_size(G, 1)
    __G_T_30286_stored_30290 = glam_dimension_size(_G_T_30286, 1)
    _init_arg_30295 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _condition_30280, _init_arg_30295, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_bec32bb270324ac5a3af35ea73b9c51d(remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _condition_30280, G, decomp, degree, frontier, k, remaining_count, _init_arg_30295)
    _remaining_alt_30294 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30295[]))), Int(_init_arg_30295[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_30295[])), Finch.PlusOneVector(Int64[])))
    _init_arg_30295 = glam_release!(_init_arg_30295, glam_args)
    _init_arg_30309 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _condition_30280, _init_arg_30309, _remaining_alt_30294, G, decomp, degree, k, remaining, remaining_count, ) = kernel_1231044bd575400a8fa67ef1c83590c3(frontier, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _condition_30280, _remaining_alt_30294, G, decomp, degree, k, remaining, remaining_count, _init_arg_30309)
    frontier = glam_release!(frontier, glam_args)
    _frontier_alt_30308 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30309[]))), Int(_init_arg_30309[])))
    _init_arg_30309 = glam_release!(_init_arg_30309, glam_args)
    __frontier_alt_30308_nnz_count_30311 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    while _condition_30280[]
        _condition_30280 = glam_release!(_condition_30280, glam_args)
        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(degree, 0), ))
        frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_30281 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _remaining_in_dense_30296 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _frontier_in_dense_30310 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _condition_30281, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_63a72e1b5cf04e55bb55473cdfa86a88(k, degree, remaining, decomp, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, G, remaining_count, frontier, frontier_count, _condition_30281, _remaining_in_dense_30296, _frontier_in_dense_30310, finch_size(degree, 0), finch_size(remaining, 0))
        while _condition_30281[]
            _condition_30281 = glam_release!(_condition_30281, glam_args)
            _remaining_count_30272 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            glam_release!(remaining_count, glam_args)
            (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_630e7c579fd34752b4f0d7049600bfe7(remaining_count, frontier_count, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, _remaining_count_30272)
            frontier_count = glam_release!(frontier_count, glam_args)
            if _frontier_in_dense_30310[]
                if _remaining_in_dense_30296[]
                    _remaining_in_dense_30296 = glam_release!(_remaining_in_dense_30296, glam_args)
                    _remaining_stored_30299 = glam_nnz(remaining, _remaining_nnz_count_30297, 0)
                    _remaining_est_30300 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_30298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a8c1524da0c84ef3b449ae0d8604ac4e(_remaining_stored_30299, _frontier_alt_30308, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining_count, _remaining_est_30300, _remaining_use_dense_30298)
                    _remaining_est_30300 = glam_release!(_remaining_est_30300, glam_args)
                    _remaining_stored_30299 = glam_release!(_remaining_stored_30299, glam_args)
                    if _remaining_use_dense_30298[]
                        _remaining_nnz_delta_30639 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_30297, ) = kernel_7933cf2e68e74b1baefdbf8e660c9825(remaining, _frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining_count, _remaining_nnz_count_30297, _remaining_nnz_delta_30639, finch_size(remaining, 0))
                        _remaining_nnz_delta_30639 = glam_release!(_remaining_nnz_delta_30639, glam_args)
                        _remaining_use_dense_30298 = glam_release!(_remaining_use_dense_30298, glam_args)
                        _remaining_stored_30301 = glam_nnz(remaining, _remaining_nnz_count_30297, 0)
                        _remaining_use_dense_30298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_30302 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_to_sparse_30302, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c8d769963aee43269b4fd289a48ff86e(_remaining_stored_30301, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_30298, _remaining_to_sparse_30302)
                        _remaining_stored_30301 = glam_release!(_remaining_stored_30301, glam_args)
                        if _remaining_to_sparse_30302[]
                            _remaining_to_sparse_30302 = glam_release!(_remaining_to_sparse_30302, glam_args)
                            _remaining_alt_30294 = glam_release!(_remaining_alt_30294, glam_args)
                            _remaining_alt_30294 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c991c64e34be4031887b2fe529a18133(remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_30294, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_30302 = glam_release!(_remaining_to_sparse_30302, glam_args)
                        end
                    else
                        _remaining_alt_30294 = glam_release!(_remaining_alt_30294, glam_args)
                        _remaining_alt_30294 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_02f22350dd2d42cbb18d49bcae69b061(remaining, _frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_in_dense_30310, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_30294, finch_size(remaining, 0))
                    end
                else
                    _remaining_in_dense_30296 = glam_release!(_remaining_in_dense_30296, glam_args)
                    __remaining_alt_30294_stored_30303 = glam_dimension_size(_remaining_alt_30294, 0)
                    _remaining_est_30304 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_30298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_a8c1524da0c84ef3b449ae0d8604ac4e(__remaining_alt_30294_stored_30303, _frontier_alt_30308, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining_count, _remaining_est_30304, _remaining_use_dense_30298)
                    __remaining_alt_30294_stored_30303 = glam_release!(__remaining_alt_30294_stored_30303, glam_args)
                    _remaining_est_30304 = glam_release!(_remaining_est_30304, glam_args)
                    if _remaining_use_dense_30298[]
                        _remaining_nnz_count_30297 = glam_release!(_remaining_nnz_count_30297, glam_args)
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_30294, 0), ))
                        _remaining_nnz_count_30297 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_30297, ) = kernel_6e74a07a92014db58d4bc8b13d4bb5ad(_remaining_alt_30294, _frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_in_dense_30310, G, decomp, degree, frontier, k, remaining_count, remaining, _remaining_nnz_count_30297, finch_size(_remaining_alt_30294, 0))
                        _remaining_use_dense_30298 = glam_release!(_remaining_use_dense_30298, glam_args)
                        _remaining_stored_30305 = glam_nnz(remaining, _remaining_nnz_count_30297, 0)
                        _remaining_use_dense_30298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_30306 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_to_sparse_30306, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c8d769963aee43269b4fd289a48ff86e(_remaining_stored_30305, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_30298, _remaining_to_sparse_30306)
                        _remaining_stored_30305 = glam_release!(_remaining_stored_30305, glam_args)
                        if _remaining_to_sparse_30306[]
                            _remaining_to_sparse_30306 = glam_release!(_remaining_to_sparse_30306, glam_args)
                            _remaining_alt_30294 = glam_release!(_remaining_alt_30294, glam_args)
                            _remaining_alt_30294 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c991c64e34be4031887b2fe529a18133(remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_30294, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_30306 = glam_release!(_remaining_to_sparse_30306, glam_args)
                        end
                    else
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_8faf888c8273479f921eb7add4274ef3(_remaining_alt_30294, _frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_in_dense_30310, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, finch_size(_remaining_alt_30294, 0))
                    end
                end
                _remaining_in_dense_30296 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fa99116cb5744e4ba0fe261ee5d540a3(_remaining_use_dense_30298, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_30296)
                _frontier_stored_30287 = glam_nnz(_frontier_alt_30308, __frontier_alt_30308_nnz_count_30311, 0)
            else
                _frontier_stored_30322 = glam_dimension_size(frontier, 0)
                if _remaining_in_dense_30296[]
                    _remaining_in_dense_30296 = glam_release!(_remaining_in_dense_30296, glam_args)
                    _remaining_stored_30299 = glam_nnz(remaining, _remaining_nnz_count_30297, 0)
                    _remaining_est_30300 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_30298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6d6eb8790fb44ac3bea61911e819c019(_remaining_stored_30299, frontier, _frontier_stored_30322, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, k, remaining_count, _remaining_est_30300, _remaining_use_dense_30298)
                    _frontier_stored_30322 = glam_release!(_frontier_stored_30322, glam_args)
                    _remaining_est_30300 = glam_release!(_remaining_est_30300, glam_args)
                    _remaining_stored_30299 = glam_release!(_remaining_stored_30299, glam_args)
                    if _remaining_use_dense_30298[]
                        _remaining_nnz_delta_31087 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_30297, ) = kernel_64cea2dfb6ec4757bd3bf3f35f6be950(remaining, frontier, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, k, remaining_count, _remaining_nnz_count_30297, _remaining_nnz_delta_31087, finch_size(remaining, 0))
                        _remaining_nnz_delta_31087 = glam_release!(_remaining_nnz_delta_31087, glam_args)
                        _remaining_use_dense_30298 = glam_release!(_remaining_use_dense_30298, glam_args)
                        _remaining_stored_30301 = glam_nnz(remaining, _remaining_nnz_count_30297, 0)
                        _remaining_use_dense_30298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_30302 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_to_sparse_30302, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c8d769963aee43269b4fd289a48ff86e(_remaining_stored_30301, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_30298, _remaining_to_sparse_30302)
                        _remaining_stored_30301 = glam_release!(_remaining_stored_30301, glam_args)
                        if _remaining_to_sparse_30302[]
                            _remaining_to_sparse_30302 = glam_release!(_remaining_to_sparse_30302, glam_args)
                            _remaining_alt_30294 = glam_release!(_remaining_alt_30294, glam_args)
                            _remaining_alt_30294 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c991c64e34be4031887b2fe529a18133(remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_30294, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_30302 = glam_release!(_remaining_to_sparse_30302, glam_args)
                        end
                    else
                        _remaining_alt_30294 = glam_release!(_remaining_alt_30294, glam_args)
                        _remaining_alt_30294 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_1f30411414ab45f3b3003f06422cd879(remaining, frontier, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_use_dense_30298, G, decomp, degree, k, remaining_count, _remaining_alt_30294, finch_size(remaining, 0))
                    end
                else
                    _remaining_in_dense_30296 = glam_release!(_remaining_in_dense_30296, glam_args)
                    __remaining_alt_30294_stored_30303 = glam_dimension_size(_remaining_alt_30294, 0)
                    _remaining_est_30304 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _remaining_use_dense_30298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_6d6eb8790fb44ac3bea61911e819c019(__remaining_alt_30294_stored_30303, frontier, _frontier_stored_30322, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, k, remaining_count, _remaining_est_30304, _remaining_use_dense_30298)
                    __remaining_alt_30294_stored_30303 = glam_release!(__remaining_alt_30294_stored_30303, glam_args)
                    _frontier_stored_30322 = glam_release!(_frontier_stored_30322, glam_args)
                    _remaining_est_30304 = glam_release!(_remaining_est_30304, glam_args)
                    if _remaining_use_dense_30298[]
                        _remaining_nnz_count_30297 = glam_release!(_remaining_nnz_count_30297, glam_args)
                        remaining = glam_release!(remaining, glam_args)
                        remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_30294, 0), ))
                        _remaining_nnz_count_30297 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_nnz_count_30297, ) = kernel_5ab9e6c8d6c04fdc8dce9cacba12a636(_remaining_alt_30294, frontier, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, G, decomp, degree, k, remaining_count, remaining, _remaining_nnz_count_30297, finch_size(_remaining_alt_30294, 0))
                        _remaining_use_dense_30298 = glam_release!(_remaining_use_dense_30298, glam_args)
                        _remaining_stored_30305 = glam_nnz(remaining, _remaining_nnz_count_30297, 0)
                        _remaining_use_dense_30298 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        _remaining_to_sparse_30306 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_to_sparse_30306, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c8d769963aee43269b4fd289a48ff86e(_remaining_stored_30305, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining_count, _remaining_use_dense_30298, _remaining_to_sparse_30306)
                        _remaining_stored_30305 = glam_release!(_remaining_stored_30305, glam_args)
                        if _remaining_to_sparse_30306[]
                            _remaining_to_sparse_30306 = glam_release!(_remaining_to_sparse_30306, glam_args)
                            _remaining_alt_30294 = glam_release!(_remaining_alt_30294, glam_args)
                            _remaining_alt_30294 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                            (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_c991c64e34be4031887b2fe529a18133(remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining_count, _remaining_alt_30294, finch_size(remaining, 0))
                        else
                            _remaining_to_sparse_30306 = glam_release!(_remaining_to_sparse_30306, glam_args)
                        end
                    else
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_b78e15d2fba44761963c68b0d60d5e49(_remaining_alt_30294, frontier, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_use_dense_30298, G, decomp, degree, k, remaining, remaining_count, finch_size(_remaining_alt_30294, 0))
                    end
                end
                _remaining_in_dense_30296 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, _remaining_use_dense_30298, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fa99116cb5744e4ba0fe261ee5d540a3(_remaining_use_dense_30298, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, frontier, k, remaining, remaining_count, _remaining_in_dense_30296)
                _frontier_stored_30287 = glam_dimension_size(frontier, 0)
            end
            if _remaining_use_dense_30298[]
                _remaining_use_dense_30298 = glam_release!(_remaining_use_dense_30298, glam_args)
                _remaining_stored_30289 = glam_nnz(remaining, _remaining_nnz_count_30297, 0)
                _push_pull_cost_30291 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30292 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30293 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _push_pull_condition_30293, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3967bb36a8e94ce7916daa447f126f8b(_frontier_stored_30287, G, _G_stored_30288, _remaining_stored_30289, _G_T_30286, __G_T_30286_stored_30290, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_30291, _push_pull_cost_30292, _push_pull_condition_30293)
                _frontier_stored_30287 = glam_release!(_frontier_stored_30287, glam_args)
                _push_pull_cost_30291 = glam_release!(_push_pull_cost_30291, glam_args)
                _push_pull_cost_30292 = glam_release!(_push_pull_cost_30292, glam_args)
                _remaining_stored_30289 = glam_release!(_remaining_stored_30289, glam_args)
                if _frontier_in_dense_30310[]
                    _frontier_in_dense_30310 = glam_release!(_frontier_in_dense_30310, glam_args)
                    if _push_pull_condition_30293[]
                        _push_pull_condition_30293 = glam_release!(_push_pull_condition_30293, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_5402ba5fadd241feb25a034b527cecdc(_frontier_alt_30308, G, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _remaining_alt_30294, _remaining_in_dense_30296, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_30308, 0), finch_size(G, 1))
                    else
                        _push_pull_condition_30293 = glam_release!(_push_pull_condition_30293, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_30286, 0), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_ae796f5398e14e0da18c30fbd539a896(_frontier_alt_30308, _G_T_30286, remaining, __G_T_30286_stored_30290, _G_stored_30288, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining_count, delta, finch_size(_frontier_alt_30308, 0), finch_size(_G_T_30286, 0))
                    end
                else
                    _frontier_in_dense_30310 = glam_release!(_frontier_in_dense_30310, glam_args)
                    if _push_pull_condition_30293[]
                        _push_pull_condition_30293 = glam_release!(_push_pull_condition_30293, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_0142cf2f343347e18e1af24a385e1e67(frontier, G, remaining, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    else
                        _push_pull_condition_30293 = glam_release!(_push_pull_condition_30293, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_30286, 0), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_2f471d7ed7334a94a43bb0b6b4c3abaa(frontier, _G_T_30286, remaining, __G_T_30286_stored_30290, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, k, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_30286, 0))
                    end
                end
                _degree_30273 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(remaining, 0), ))
                _semiring_operand_30284 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(remaining, 0), ))
                glam_release!(degree, glam_args)
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, _semiring_operand_30284, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_d5cefd0eaa174013a51a974da744b99d(remaining, degree, delta, k, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, frontier, remaining_count, _degree_30273, _semiring_operand_30284, finch_size(remaining, 0))
                delta = glam_release!(delta, glam_args)
                _remaining_stored_30313 = glam_nnz(remaining, _remaining_nnz_count_30297, 0)
                _frontier_est_30314 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_30312 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_use_dense_30312, _remaining_alt_30294, _remaining_in_dense_30296, _semiring_operand_30284, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_da4cd1895b4849609d6c5ad9cdca0a23(_semiring_operand_30284, _remaining_stored_30313, _frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_30314, _frontier_use_dense_30312)
                _frontier_est_30314 = glam_release!(_frontier_est_30314, glam_args)
                _remaining_stored_30313 = glam_release!(_remaining_stored_30313, glam_args)
                if _frontier_use_dense_30312[]
                    __frontier_alt_30308_nnz_count_30311 = glam_release!(__frontier_alt_30308_nnz_count_30311, glam_args)
                    _frontier_alt_30308 = glam_release!(_frontier_alt_30308, glam_args)
                    _frontier_alt_30308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(remaining, 0), ))
                    __frontier_alt_30308_nnz_count_30311 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, __frontier_alt_30308_nnz_count_30311, ) = kernel_276576b019df46ff91fb20ffce892fa2(remaining, _semiring_operand_30284, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining_count, _frontier_alt_30308, __frontier_alt_30308_nnz_count_30311, finch_size(remaining, 0))
                    _frontier_use_dense_30312 = glam_release!(_frontier_use_dense_30312, glam_args)
                    _semiring_operand_30284 = glam_release!(_semiring_operand_30284, glam_args)
                    __frontier_alt_30308_stored_30315 = glam_nnz(_frontier_alt_30308, __frontier_alt_30308_nnz_count_30311, 0)
                    _frontier_use_dense_30312 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _frontier_to_sparse_30316 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_to_sparse_30316, _frontier_use_dense_30312, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fd543af08a5b46cda8b465a8c98542a8(__frontier_alt_30308_stored_30315, _frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_use_dense_30312, _frontier_to_sparse_30316)
                    __frontier_alt_30308_stored_30315 = glam_release!(__frontier_alt_30308_stored_30315, glam_args)
                    if _frontier_to_sparse_30316[]
                        _frontier_to_sparse_30316 = glam_release!(_frontier_to_sparse_30316, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_30308, 0), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_use_dense_30312, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f0c1de12f7894d5a81607a05da2f105a(_frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_use_dense_30312, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_30308, 0))
                    else
                        _frontier_to_sparse_30316 = glam_release!(_frontier_to_sparse_30316, glam_args)
                    end
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(remaining, 0), ))
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_use_dense_30312, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_4b7195fc9dd44424bdd577cc26cf5fdc(remaining, _semiring_operand_30284, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_use_dense_30312, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, k, remaining_count, frontier, finch_size(remaining, 0))
                    _semiring_operand_30284 = glam_release!(_semiring_operand_30284, glam_args)
                end
                _frontier_in_dense_30310 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_09ccc6f4366b40b79005a64d5e5aed63(_frontier_use_dense_30312, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_30310)
                _frontier_use_dense_30312 = glam_release!(_frontier_use_dense_30312, glam_args)
            else
                _remaining_use_dense_30298 = glam_release!(_remaining_use_dense_30298, glam_args)
                _remaining_stored_30289 = glam_dimension_size(_remaining_alt_30294, 0)
                _push_pull_cost_30291 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_cost_30292 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _push_pull_condition_30293 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _push_pull_condition_30293, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_3967bb36a8e94ce7916daa447f126f8b(_frontier_stored_30287, G, _G_stored_30288, _remaining_stored_30289, _G_T_30286, __G_T_30286_stored_30290, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, decomp, degree, frontier, k, remaining, remaining_count, _push_pull_cost_30291, _push_pull_cost_30292, _push_pull_condition_30293)
                _frontier_stored_30287 = glam_release!(_frontier_stored_30287, glam_args)
                _push_pull_cost_30291 = glam_release!(_push_pull_cost_30291, glam_args)
                _push_pull_cost_30292 = glam_release!(_push_pull_cost_30292, glam_args)
                _remaining_stored_30289 = glam_release!(_remaining_stored_30289, glam_args)
                if _frontier_in_dense_30310[]
                    _frontier_in_dense_30310 = glam_release!(_frontier_in_dense_30310, glam_args)
                    if _push_pull_condition_30293[]
                        _push_pull_condition_30293 = glam_release!(_push_pull_condition_30293, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_952b846fb9ef4e088cfa5a904073531a(_frontier_alt_30308, G, _remaining_alt_30294, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _remaining_in_dense_30296, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_30308, 0), finch_size(G, 1))
                    else
                        _push_pull_condition_30293 = glam_release!(_push_pull_condition_30293, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_30286, 0), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_07b178375dab463284fe0bd5146543d2(_frontier_alt_30308, _G_T_30286, _remaining_alt_30294, __G_T_30286_stored_30290, _G_stored_30288, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, delta, finch_size(_frontier_alt_30308, 0), finch_size(_G_T_30286, 0))
                    end
                else
                    _frontier_in_dense_30310 = glam_release!(_frontier_in_dense_30310, glam_args)
                    if _push_pull_condition_30293[]
                        _push_pull_condition_30293 = glam_release!(_push_pull_condition_30293, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_9c0f3615e87346a6a489b69361f0f479(frontier, G, _remaining_alt_30294, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_in_dense_30296, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(G, 1))
                    else
                        _push_pull_condition_30293 = glam_release!(_push_pull_condition_30293, glam_args)
                        delta = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_G_T_30286, 0), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, delta, frontier, k, remaining, remaining_count, ) = kernel_12b3060cfb3f47a9a1a830fd77b21f63(frontier, _G_T_30286, _remaining_alt_30294, __G_T_30286_stored_30290, _G_stored_30288, _frontier_alt_30308, _remaining_in_dense_30296, G, decomp, degree, k, remaining, remaining_count, delta, finch_size(frontier, 0), finch_size(_G_T_30286, 0))
                    end
                end
                _degree_30273 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_remaining_alt_30294, 0), ))
                _semiring_operand_30284 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_remaining_alt_30294, 0), ))
                glam_release!(degree, glam_args)
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, _semiring_operand_30284, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f884af11f365431bbf42245d1a96522a(_remaining_alt_30294, degree, delta, k, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_in_dense_30296, G, decomp, frontier, remaining, remaining_count, _degree_30273, _semiring_operand_30284, finch_size(_remaining_alt_30294, 0))
                delta = glam_release!(delta, glam_args)
                __remaining_alt_30294_stored_30318 = glam_dimension_size(_remaining_alt_30294, 0)
                _frontier_est_30319 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _frontier_use_dense_30317 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_use_dense_30317, _remaining_alt_30294, _remaining_in_dense_30296, _semiring_operand_30284, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_da4cd1895b4849609d6c5ad9cdca0a23(_semiring_operand_30284, __remaining_alt_30294_stored_30318, _frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_est_30319, _frontier_use_dense_30317)
                __remaining_alt_30294_stored_30318 = glam_release!(__remaining_alt_30294_stored_30318, glam_args)
                _frontier_est_30319 = glam_release!(_frontier_est_30319, glam_args)
                if _frontier_use_dense_30317[]
                    __frontier_alt_30308_nnz_count_30311 = glam_release!(__frontier_alt_30308_nnz_count_30311, glam_args)
                    _frontier_alt_30308 = glam_release!(_frontier_alt_30308, glam_args)
                    _frontier_alt_30308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_30294, 0), ))
                    __frontier_alt_30308_nnz_count_30311 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, __frontier_alt_30308_nnz_count_30311, ) = kernel_483a8e9763e3479cb8d76616f089570f(_remaining_alt_30294, _semiring_operand_30284, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_alt_30308, __frontier_alt_30308_nnz_count_30311, finch_size(_remaining_alt_30294, 0))
                    _frontier_use_dense_30317 = glam_release!(_frontier_use_dense_30317, glam_args)
                    _semiring_operand_30284 = glam_release!(_semiring_operand_30284, glam_args)
                    __frontier_alt_30308_stored_30320 = glam_nnz(_frontier_alt_30308, __frontier_alt_30308_nnz_count_30311, 0)
                    _frontier_use_dense_30317 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _frontier_to_sparse_30321 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_to_sparse_30321, _frontier_use_dense_30317, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_fd543af08a5b46cda8b465a8c98542a8(__frontier_alt_30308_stored_30320, _frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_use_dense_30317, _frontier_to_sparse_30321)
                    __frontier_alt_30308_stored_30320 = glam_release!(__frontier_alt_30308_stored_30320, glam_args)
                    if _frontier_to_sparse_30321[]
                        _frontier_to_sparse_30321 = glam_release!(_frontier_to_sparse_30321, glam_args)
                        frontier = glam_release!(frontier, glam_args)
                        frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_30308, 0), ))
                        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_use_dense_30317, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_f0c1de12f7894d5a81607a05da2f105a(_frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_use_dense_30317, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_frontier_alt_30308, 0))
                    else
                        _frontier_to_sparse_30321 = glam_release!(_frontier_to_sparse_30321, glam_args)
                    end
                else
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_remaining_alt_30294, 0), ))
                    (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_use_dense_30317, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_eaea467b84f740a481d797ec066efa4a(_remaining_alt_30294, _semiring_operand_30284, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_use_dense_30317, _remaining_in_dense_30296, G, decomp, degree, k, remaining, remaining_count, frontier, finch_size(_remaining_alt_30294, 0))
                    _semiring_operand_30284 = glam_release!(_semiring_operand_30284, glam_args)
                end
                _frontier_in_dense_30310 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, ) = kernel_09ccc6f4366b40b79005a64d5e5aed63(_frontier_use_dense_30317, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, _frontier_in_dense_30310)
                _frontier_use_dense_30317 = glam_release!(_frontier_use_dense_30317, glam_args)
            end
            if _frontier_in_dense_30310[]
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_f82ed8f5144a4aa4aba049636b7d558b(_frontier_alt_30308, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, frontier_count, finch_size(_frontier_alt_30308, 0))
            else
                frontier_count = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_5aec9ac7a4f64198a2791dbb79983e5f(frontier, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, k, remaining, remaining_count, frontier_count, finch_size(frontier, 0))
            end
            _condition_30281 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _condition_30281, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, frontier_count, k, remaining, remaining_count, ) = kernel_e193144f48974fbc8f730e2742c45d00(frontier_count, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_dense_30296, G, decomp, degree, frontier, k, remaining, remaining_count, _condition_30281)
        end
        _condition_30281 = glam_release!(_condition_30281, glam_args)
        _remaining_in_alt_30307 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, _remaining_in_alt_30307, G, decomp, degree, k, remaining, remaining_count, ) = kernel_44222c881fa14ff48be90c19c0c68d05(_remaining_in_dense_30296, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, k, remaining, remaining_count, _remaining_in_alt_30307)
        _remaining_in_dense_30296 = glam_release!(_remaining_in_dense_30296, glam_args)
        frontier = glam_release!(frontier, glam_args)
        frontier_count = glam_release!(frontier_count, glam_args)
        if _remaining_in_alt_30307[]
            _remaining_in_alt_30307 = glam_release!(_remaining_in_alt_30307, glam_args)
            _remaining_nnz_count_30297 = glam_release!(_remaining_nnz_count_30297, glam_args)
            remaining = glam_release!(remaining, glam_args)
            remaining = glam_acquire(glam_alloc_3, GLAM_POOL_3, (finch_size(_remaining_alt_30294, 0), ))
            _remaining_nnz_count_30297 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, _remaining_alt_30294, G, decomp, degree, k, remaining, remaining_count, _remaining_nnz_count_30297, ) = kernel_2299be932d364d7394283093d5bbf742(_remaining_alt_30294, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _frontier_in_dense_30310, G, decomp, degree, k, remaining_count, remaining, _remaining_nnz_count_30297, finch_size(_remaining_alt_30294, 0))
        else
            _remaining_in_alt_30307 = glam_release!(_remaining_in_alt_30307, glam_args)
        end
        if _frontier_in_dense_30310[]
            _frontier_in_dense_30310 = glam_release!(_frontier_in_dense_30310, glam_args)
        else
            _frontier_in_dense_30310 = glam_release!(_frontier_in_dense_30310, glam_args)
        end
        _condition_30280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _condition_30280, _frontier_alt_30308, _remaining_alt_30294, G, decomp, degree, k, remaining, remaining_count, ) = kernel_fd8117166cc343c885d8bc4a1804cf69(remaining_count, __G_T_30286_stored_30290, _G_T_30286, _G_stored_30288, _frontier_alt_30308, _remaining_alt_30294, G, decomp, degree, k, remaining, _condition_30280)
    end
    _condition_30280 = glam_release!(_condition_30280, glam_args)
    return (decomp, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = kcore_all(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
