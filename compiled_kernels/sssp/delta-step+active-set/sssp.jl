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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#13357 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#13357, G, source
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#13358 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#13358, D, G, source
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13387 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13388 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13388, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{true, Bool}(true)
        v5 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_e4523a2b0ea4467daf0918c8ca43ac06_scalars(v0,v1,v2,v3,v4,v5,v7,v8)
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

function kernel_e4523a2b0ea4467daf0918c8ca43ac06(v0, v1, v2, v3, v4, v5, v7, v8)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_e4523a2b0ea4467daf0918c8ca43ac06_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#13362 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#13359, #init_arg#13362, #start#13360, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
    Finch.@finch_kernel function kernel_108ba851b1ff4e8fa81d42ec24ad5116_scalars(v0,v1,v2,v3,v4,v5)
        v2[] := 2.0
        v3 .= Inf
        for v8 = 1:v5
            v3[] <<min>>= v0[v8]
        end
        v4[] := finch_size(v0,0)
        return v2,v4,v3,v0,v1
    end
end)

function kernel_108ba851b1ff4e8fa81d42ec24ad5116(v0, v1, v2, v3, v4, v5)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_108ba851b1ff4e8fa81d42ec24ad5116_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13369 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13386 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13361, #condition#13386, #delta#13359, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_006f9e62e4e649b1911b2c426f52c239_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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

function kernel_006f9e62e4e649b1911b2c426f52c239(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{true, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_006f9e62e4e649b1911b2c426f52c239_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#13375 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#13361, #delta#13359, #init_arg#13375, #start#13360, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_ff83ec393f134e448db0739021c9927c_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := finch_size(v0,0)
        return v1,v2,v5,v3,v0,v4
    end
end)

function kernel_ff83ec393f134e448db0739021c9927c(v0, v1, v2, v3, v4, v5)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_ff83ec393f134e448db0739021c9927c_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: #D_bucket#13361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13374 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13371 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13376 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13399 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_reached#13374, #bucket#13370, #condition#13376, #delta#13359, #init_arg#13399, #start#13360, D, G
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
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_5b2be2f537644206b9b6d5576eaf7f1e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        v9[] := finch_size(v0,0)
        return v1,v6,v8,v2,v9,v3,v4,v5
    end
end)

function kernel_5b2be2f537644206b9b6d5576eaf7f1e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_5b2be2f537644206b9b6d5576eaf7f1e_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #D_reached#13374 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13376 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#13400 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#13390, #bucket#13370, #condition#13376, #delta#13359, #init_arg#13400, #start#13360, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_acdcd30db010408c9f08f219f0aaa617_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := finch_size(v0,0)
        return v1,v2,v3,v4,v8,v5,v6,v7
    end
end)

function kernel_acdcd30db010408c9f08f219f0aaa617(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_acdcd30db010408c9f08f219f0aaa617_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 8
# arguments: #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13376 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#13410 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#13374_new#13397, #bucket#13370, #condition#13376, #delta#13359, #init_arg#13410, #start#13360, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_86f959eb18d54212a2d038612a0d3547_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := finch_size(v0,0)
        return v1,v2,v3,v4,v8,v5,v6,v7
    end
end)

function kernel_86f959eb18d54212a2d038612a0d3547(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_86f959eb18d54212a2d038612a0d3547_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13376 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#13420 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#13374_new#13397, ##active#13390_alt#13409, #bucket#13370, #condition#13376, #delta#13359, #init_arg#13420, #start#13360, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_fd0d87d6e2604aab8e3999e077926e90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := finch_size(v0,0)
        return v0,v1,v2,v3,v4,v8,v5,v6,v7
    end
end)

function kernel_fd0d87d6e2604aab8e3999e077926e90(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_fd0d87d6e2604aab8e3999e077926e90_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13398 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13390_in_dense#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13390_nnz_count#13412 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_in_dense#13411, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #changed#13398, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G, ##active#13390_nnz_count#13412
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
    Finch.@finch_kernel function kernel_ae1a0948b2cf482e95e84c007243f324_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_ae1a0948b2cf482e95e84c007243f324(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_ae1a0948b2cf482e95e84c007243f324_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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

# block kernel 11
# arguments: ##active#13390_stored#13424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_est#13426 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13374_new#13397_use_dense#13423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_use_dense#13423, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_1190f529a4e84817bcdcc1b92bb42c90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v4,v16,v5,v3,v6,v2,v7,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

function kernel_1190f529a4e84817bcdcc1b92bb42c90(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_1190f529a4e84817bcdcc1b92bb42c90_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_nnz_count#13422 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13374_new#13397_alt#13419, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G, ###D_reached#13374_new#13397_nnz_count#13422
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
    Finch.@finch_kernel function kernel_f7a65fb8e57b46e7baeab7090a9d6e23_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_f7a65fb8e57b46e7baeab7090a9d6e23(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_f7a65fb8e57b46e7baeab7090a9d6e23_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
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

# block kernel 13
# arguments: ###D_reached#13374_new#13397_stored#13427 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_use_dense#13423 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13374_new#13397_to_sparse#13428 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_to_sparse#13428, ###D_reached#13374_new#13397_use_dense#13423, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_07131a1d9e90488186700a7d7b675378_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * finch_size(v1,0)))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v2,v16,v15,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_07131a1d9e90488186700a7d7b675378(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_07131a1d9e90488186700a7d7b675378_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 14
# arguments: ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_use_dense#13423 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_use_dense#13423, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_cf8143794d174260a2cd4e7961b0d39b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_cf8143794d174260a2cd4e7961b0d39b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_cf8143794d174260a2cd4e7961b0d39b_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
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

# block kernel 15
# arguments: #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_use_dense#13423 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_use_dense#13423, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_2afaa9185582415dabff6f6a47e173f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_2afaa9185582415dabff6f6a47e173f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_2afaa9185582415dabff6f6a47e173f5_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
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

# block kernel 16
# arguments: ###D_reached#13374_new#13397_use_dense#13423 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_87bbdb266f1a450fa08fa71375697e51_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_87bbdb266f1a450fa08fa71375697e51(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_87bbdb266f1a450fa08fa71375697e51_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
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

# block kernel 17
# arguments: ###active#13390_alt#13409_stored#13430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_est#13432 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13374_new#13397_use_dense#13429 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_use_dense#13429, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_334fcf4322bf43b49a3c30d1ca68afe5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v16[] := (v15[] > (0.04 * finch_size(v3,0)))
        return v4,v16,v5,v3,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v1
    end
end)

function kernel_334fcf4322bf43b49a3c30d1ca68afe5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_334fcf4322bf43b49a3c30d1ca68afe5_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_nnz_count#13422 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13374_new#13397_alt#13419, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G, ###D_reached#13374_new#13397_nnz_count#13422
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
    Finch.@finch_kernel function kernel_43385e9a9fd648da8d6e19709755781b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_43385e9a9fd648da8d6e19709755781b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_43385e9a9fd648da8d6e19709755781b_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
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

# block kernel 19
# arguments: ###D_reached#13374_new#13397_stored#13433 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_use_dense#13429 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13374_new#13397_to_sparse#13434 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_to_sparse#13434, ###D_reached#13374_new#13397_use_dense#13429, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
# reuses kernel_07131a1d9e90488186700a7d7b675378

# block kernel 20
# arguments: ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_use_dense#13429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_use_dense#13429, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
# reuses kernel_cf8143794d174260a2cd4e7961b0d39b

# block kernel 21
# arguments: ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_use_dense#13429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_use_dense#13429, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_d2956c44d3454649bdb6117465bd8f46_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_d2956c44d3454649bdb6117465bd8f46(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_d2956c44d3454649bdb6117465bd8f46_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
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

# block kernel 22
# arguments: ###D_reached#13374_new#13397_use_dense#13429 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
# reuses kernel_87bbdb266f1a450fa08fa71375697e51

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_1381cebdbcf149fc96890ce20e1a5d8b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_1381cebdbcf149fc96890ce20e1a5d8b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_1381cebdbcf149fc96890ce20e1a5d8b_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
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

# block kernel 24
# arguments: ###D_reached#13374_new#13397_stored#13414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_est#13415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b31527a27e61467b9311941293e0bce0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(v0[],finch_size(v1,0))
        v17[] := (v16[] > (0.04 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v17,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_b31527a27e61467b9311941293e0bce0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_b31527a27e61467b9311941293e0bce0_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 25
# arguments: ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_nnz_count#13412 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G, ##active#13390_nnz_count#13412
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
    Finch.@finch_kernel function kernel_6491fd98ed43429fb9f162af0f00aa75_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_6491fd98ed43429fb9f162af0f00aa75(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_6491fd98ed43429fb9f162af0f00aa75_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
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

# block kernel 26
# arguments: ##active#13390_stored#13416 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13390_to_sparse#13417 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_to_sparse#13417, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f1e1019cf37c4b46845716ea9e7371af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * finch_size(v1,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v4,v5,v6,v17,v16,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_f1e1019cf37c4b46845716ea9e7371af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_f1e1019cf37c4b46845716ea9e7371af_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 27
# arguments: #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_52f0d68d5c484c0697e1492790431fb0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_52f0d68d5c484c0697e1492790431fb0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_52f0d68d5c484c0697e1492790431fb0_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16)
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

# block kernel 28
# arguments: ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_46246b07912d4a98a7bc26edd1624a33_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_46246b07912d4a98a7bc26edd1624a33(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_46246b07912d4a98a7bc26edd1624a33_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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

# block kernel 29
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_b2f8307773b344a2b77d29c561de9f63_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_b2f8307773b344a2b77d29c561de9f63(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_b2f8307773b344a2b77d29c561de9f63_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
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

# block kernel 30
# arguments: ###D_reached#13374_new#13397_stored#13414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_est#13415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
# reuses kernel_b31527a27e61467b9311941293e0bce0

# block kernel 31
# arguments: ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_nnz_count#13412 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G, ##active#13390_nnz_count#13412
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
    Finch.@finch_kernel function kernel_aefd5382f096419aabe230c9f3215295_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_aefd5382f096419aabe230c9f3215295(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_aefd5382f096419aabe230c9f3215295_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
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

# block kernel 32
# arguments: ##active#13390_stored#13416 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13390_to_sparse#13417 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_to_sparse#13417, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
# reuses kernel_f1e1019cf37c4b46845716ea9e7371af

# block kernel 33
# arguments: #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
# reuses kernel_52f0d68d5c484c0697e1492790431fb0

# block kernel 34
# arguments: ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_5fc499f3fe8044bc9f11f23982b21a54_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_5fc499f3fe8044bc9f11f23982b21a54(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_5fc499f3fe8044bc9f11f23982b21a54_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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

# block kernel 35
# arguments: ##active#13390_use_dense#13413 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_in_dense#13411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_in_dense#13411, ##active#13390_use_dense#13413, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_8229f246dd1345f69b671ac5fec873aa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_8229f246dd1345f69b671ac5fec873aa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_8229f246dd1345f69b671ac5fec873aa_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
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

# block kernel 36
# arguments: #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13390_in_dense#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13398 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_in_dense#13411, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #changed#13398, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_3d2221afbd724c6d8fc03831a613375c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_3d2221afbd724c6d8fc03831a613375c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_3d2221afbd724c6d8fc03831a613375c_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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

# block kernel 37
# arguments: ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13361_prev#13389 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_in_dense#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13390 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13398 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_bucket#13361_prev#13389, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_in_dense#13411, #G_stored#13425, #G_stored#13431, #active#13390, #bucket#13370, #changed#13398, #delta#13359, #hi#13373, #lo#13372, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_8df62729c88b46cdb949b136ca9a05b6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_8df62729c88b46cdb949b136ca9a05b6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_8df62729c88b46cdb949b136ca9a05b6_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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

# block kernel 38
# arguments: ##active#13390_in_dense#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13390_in_alt#13418 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_dense#13421, ##D_reached#13374_new#13397, ##active#13390_alt#13409, ##active#13390_in_alt#13418, #G_stored#13425, #G_stored#13431, #bucket#13370, #delta#13359, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_e316630c819c4ec291aedbd1870fec83_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_e316630c819c4ec291aedbd1870fec83(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_e316630c819c4ec291aedbd1870fec83_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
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

# block kernel 39
# arguments: ###D_reached#13374_new#13397_in_dense#13421 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13374_new#13397_in_alt#13435 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ###D_reached#13374_new#13397_in_alt#13435, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #bucket#13370, #delta#13359, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_7bd772a3f5454bcfa9e4b2c6892e5479_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_7bd772a3f5454bcfa9e4b2c6892e5479(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7bd772a3f5454bcfa9e4b2c6892e5479_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 40
# arguments: ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13374_new#13397_nnz_count#13422 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13374_new#13397_alt#13419, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #bucket#13370, #delta#13359, #start#13360, D, G, ###D_reached#13374_new#13397_nnz_count#13422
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
    Finch.@finch_kernel function kernel_213957e931504f0ea014787e845887f0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_213957e931504f0ea014787e845887f0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_213957e931504f0ea014787e845887f0_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 41
# arguments: #bucket#13370 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13374_new#13397_alt#13419 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13374_new#13397 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13390_alt#13409 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13371 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13376 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13374_new#13397_alt#13419, ##D_reached#13374_new#13397, ##active#13390_alt#13409, #G_stored#13425, #G_stored#13431, #bucket#13370, #condition#13376, #delta#13359, #start#13360, D, G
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
    Finch.@finch_kernel function kernel_35240a4c0e2f45cfa42431cc4ea46a0f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_35240a4c0e2f45cfa42431cc4ea46a0f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_35240a4c0e2f45cfa42431cc4ea46a0f_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#13382 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#13361, #G_H#13366, #G_L#13363, #delta#13359, #init_arg#13382, #start#13360, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_103ecc927a204941a23eda633ff5a948_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        v6 .= Inf
        for v16 = 1:v8
            for v17 = 1:v9
                let v18 = v1[v17,v16]
                    if !isequal(ifelse(!((v0[] <= v18)),v18,Inf),Inf)
                        v5[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v18)),v18,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v18),v18,Inf),Inf)
                        v6[v17,v16] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v18),v18,Inf)
                    end
                end
            end
        end
        v7[] := finch_size(v2,0)
        return v3,v6,v5,v0,v7,v4,v2
    end
end)

function kernel_103ecc927a204941a23eda633ff5a948(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_103ecc927a204941a23eda633ff5a948_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 43
# arguments: #D_bucket#13361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13381 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13378 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13385 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13403 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_reached#13381, #G_H#13366, #G_L#13363, #bucket#13377, #condition#13385, #delta#13359, #init_arg#13403, #start#13360, D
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
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_4800a82c0bfb457d8758af1eab1ffc74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        v10[] := finch_size(v0,0)
        return v1,v2,v3,v7,v9,v4,v10,v5,v6
    end
end)

function kernel_4800a82c0bfb457d8758af1eab1ffc74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_4800a82c0bfb457d8758af1eab1ffc74_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 44
# arguments: #D_reached#13381 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13385 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13404 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #condition#13385, #delta#13359, #init_arg#13404, #start#13360, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_e9c55cf92cc649668ddd5eebad956773_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v9,v7,v8
    end
end)

function kernel_e9c55cf92cc649668ddd5eebad956773(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_e9c55cf92cc649668ddd5eebad956773_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 45
# arguments: #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13385 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13437 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#13381_new#13401, #G_H#13366, #G_L#13363, #bucket#13377, #condition#13385, #delta#13359, #init_arg#13437, #start#13360, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_c045637b8754443dbabe0d50d72d3f54_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := finch_size(v0,0)
        return v1,v2,v3,v4,v5,v6,v9,v7,v8
    end
end)

function kernel_c045637b8754443dbabe0d50d72d3f54(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_c045637b8754443dbabe0d50d72d3f54_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 46
# arguments: ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13385 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13447 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#13381_new#13401, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #bucket#13377, #condition#13385, #delta#13359, #init_arg#13447, #start#13360, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_ec7450f2b80d41c591b88a1257c04f22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := finch_size(v0,0)
        return v0,v1,v2,v3,v4,v5,v6,v9,v7,v8
    end
end)

function kernel_ec7450f2b80d41c591b88a1257c04f22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_ec7450f2b80d41c591b88a1257c04f22_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 47
# arguments: #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13402 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13392_in_dense#13438 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13392_nnz_count#13439 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_in_dense#13438, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #changed#13402, #delta#13359, #hi#13380, #lo#13379, #start#13360, D, ##active#13392_nnz_count#13439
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
    Finch.@finch_kernel function kernel_d284edd92de5447ebf9623314ac4abfa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_d284edd92de5447ebf9623314ac4abfa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_d284edd92de5447ebf9623314ac4abfa_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19)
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

# block kernel 48
# arguments: ##active#13392_stored#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_est#13453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13381_new#13401_use_dense#13450 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_use_dense#13450, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_07b32c22c0144da7953d4919f253f7eb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v17[] := (v16[] > (0.04 * finch_size(v3,0)))
        return v4,v17,v5,v3,v2,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_07b32c22c0144da7953d4919f253f7eb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_07b32c22c0144da7953d4919f253f7eb_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 49
# arguments: #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_nnz_count#13449 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13381_new#13401_alt#13446, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D, ###D_reached#13381_new#13401_nnz_count#13449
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
    Finch.@finch_kernel function kernel_ca2767d6388e4bffbc3099bdb819c0ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_ca2767d6388e4bffbc3099bdb819c0ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_ca2767d6388e4bffbc3099bdb819c0ac_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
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

# block kernel 50
# arguments: ###D_reached#13381_new#13401_stored#13454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_use_dense#13450 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13381_new#13401_to_sparse#13455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_to_sparse#13455, ###D_reached#13381_new#13401_use_dense#13450, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_96e4470ef11a4b5e8f8690def7f7276a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * finch_size(v1,0)))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_96e4470ef11a4b5e8f8690def7f7276a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_96e4470ef11a4b5e8f8690def7f7276a_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 51
# arguments: ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_use_dense#13450 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_use_dense#13450, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_fa7fc8a482714c3cbf7ce1f8bb2d819c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_fa7fc8a482714c3cbf7ce1f8bb2d819c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_fa7fc8a482714c3cbf7ce1f8bb2d819c_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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

# block kernel 52
# arguments: #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13381_new#13401_use_dense#13450 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_use_dense#13450, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_9fc4bfe1e90f4e1a858875a3876e1ec5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_9fc4bfe1e90f4e1a858875a3876e1ec5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_9fc4bfe1e90f4e1a858875a3876e1ec5_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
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

# block kernel 53
# arguments: ###D_reached#13381_new#13401_use_dense#13450 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_76c6e59babe7438f9105c03bc44ab140_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_76c6e59babe7438f9105c03bc44ab140(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_76c6e59babe7438f9105c03bc44ab140_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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

# block kernel 54
# arguments: ###active#13392_alt#13436_stored#13457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_est#13459 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13381_new#13401_use_dense#13456 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_use_dense#13456, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f9a68e52a7d34fcaae707873c2f467a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v17[] := (v16[] > (0.04 * finch_size(v3,0)))
        return v4,v17,v5,v3,v6,v2,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_f9a68e52a7d34fcaae707873c2f467a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_f9a68e52a7d34fcaae707873c2f467a9_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 55
# arguments: ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_nnz_count#13449 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13381_new#13401_alt#13446, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D, ###D_reached#13381_new#13401_nnz_count#13449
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
    Finch.@finch_kernel function kernel_176ec1d45bb047e19a3d993a4d59639b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_176ec1d45bb047e19a3d993a4d59639b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_176ec1d45bb047e19a3d993a4d59639b_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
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

# block kernel 56
# arguments: ###D_reached#13381_new#13401_stored#13460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_use_dense#13456 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13381_new#13401_to_sparse#13461 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_to_sparse#13461, ###D_reached#13381_new#13401_use_dense#13456, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
# reuses kernel_96e4470ef11a4b5e8f8690def7f7276a

# block kernel 57
# arguments: ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_use_dense#13456 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_use_dense#13456, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
# reuses kernel_fa7fc8a482714c3cbf7ce1f8bb2d819c

# block kernel 58
# arguments: ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13381_new#13401_use_dense#13456 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_use_dense#13456, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_89be04d50d444fc9b38a53f078f66a5f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_89be04d50d444fc9b38a53f078f66a5f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_89be04d50d444fc9b38a53f078f66a5f_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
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

# block kernel 59
# arguments: ###D_reached#13381_new#13401_use_dense#13456 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
# reuses kernel_76c6e59babe7438f9105c03bc44ab140

# block kernel 60
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_5c6d3cbfc1e540be81af083453af841e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_5c6d3cbfc1e540be81af083453af841e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_5c6d3cbfc1e540be81af083453af841e_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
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

# block kernel 61
# arguments: ###D_reached#13381_new#13401_stored#13441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_est#13442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5331c1ba80004579a358b60f55ed85fb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],finch_size(v1,0))
        v18[] := (v17[] > (0.04 * finch_size(v1,0)))
        return v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_5331c1ba80004579a358b60f55ed85fb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_5331c1ba80004579a358b60f55ed85fb_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 62
# arguments: ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_nnz_count#13439 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D, ##active#13392_nnz_count#13439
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
    Finch.@finch_kernel function kernel_bfbbad8ed5c84afb928176c891d8613e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_bfbbad8ed5c84afb928176c891d8613e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_bfbbad8ed5c84afb928176c891d8613e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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

# block kernel 63
# arguments: ##active#13392_stored#13443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13392_to_sparse#13444 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_to_sparse#13444, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c7f9dcf6d6f6499fa9280a63f2aea15d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * finch_size(v1,0)))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v7,v8,v18,v17,v9,v10,v1,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_c7f9dcf6d6f6499fa9280a63f2aea15d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_c7f9dcf6d6f6499fa9280a63f2aea15d_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 64
# arguments: #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_9be45eb5c1734ace9b3a0eb50c61e2a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_9be45eb5c1734ace9b3a0eb50c61e2a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_9be45eb5c1734ace9b3a0eb50c61e2a3_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17)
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

# block kernel 65
# arguments: ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_62183bb1c4dd4f66a2830d2adef744eb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_62183bb1c4dd4f66a2830d2adef744eb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_62183bb1c4dd4f66a2830d2adef744eb_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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

# block kernel 66
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_152d8705b03949bf88f7c6a414c5adba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_152d8705b03949bf88f7c6a414c5adba(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_152d8705b03949bf88f7c6a414c5adba_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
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

# block kernel 67
# arguments: ###D_reached#13381_new#13401_stored#13441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_est#13442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
# reuses kernel_5331c1ba80004579a358b60f55ed85fb

# block kernel 68
# arguments: ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_nnz_count#13439 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D, ##active#13392_nnz_count#13439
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
    Finch.@finch_kernel function kernel_48897bacbd3240e7ac96a58df8ea00a6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_48897bacbd3240e7ac96a58df8ea00a6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_48897bacbd3240e7ac96a58df8ea00a6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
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

# block kernel 69
# arguments: ##active#13392_stored#13443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13392_to_sparse#13444 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_to_sparse#13444, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
# reuses kernel_c7f9dcf6d6f6499fa9280a63f2aea15d

# block kernel 70
# arguments: #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
# reuses kernel_9be45eb5c1734ace9b3a0eb50c61e2a3

# block kernel 71
# arguments: ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_08801be04c8b4e2da7e7e32703866333_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_08801be04c8b4e2da7e7e32703866333(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_08801be04c8b4e2da7e7e32703866333_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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

# block kernel 72
# arguments: ##active#13392_use_dense#13440 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_in_dense#13438 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_in_dense#13438, ##active#13392_use_dense#13440, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_d8f3417781a74a1ca0a0ea3982a9ab4c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_d8f3417781a74a1ca0a0ea3982a9ab4c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_d8f3417781a74a1ca0a0ea3982a9ab4c_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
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

# block kernel 73
# arguments: #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13392_in_dense#13438 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13402 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_in_dense#13438, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #changed#13402, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_1db156b9ec1a4dc4a75a556b7a4593de_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_1db156b9ec1a4dc4a75a556b7a4593de(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_1db156b9ec1a4dc4a75a556b7a4593de_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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

# block kernel 74
# arguments: ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13361_prev#13391 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_in_dense#13438 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13392 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13402 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_bucket#13361_prev#13391, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_in_dense#13438, #G_H#13366, #G_L#13363, #active#13392, #bucket#13377, #changed#13402, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_a6665cebdaa541e7b0aa6fcc8baeb2f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_a6665cebdaa541e7b0aa6fcc8baeb2f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_a6665cebdaa541e7b0aa6fcc8baeb2f5_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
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

# block kernel 75
# arguments: ##active#13392_in_dense#13438 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13392_in_alt#13445 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_dense#13448, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, ##active#13392_in_alt#13445, #G_H#13366, #G_L#13363, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_36778790e82247e68b7095f4129f65c0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_36778790e82247e68b7095f4129f65c0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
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
    glam_results = kernel_36778790e82247e68b7095f4129f65c0_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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

# block kernel 76
# arguments: ###D_reached#13381_new#13401_in_dense#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_in_alt#13462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ###D_reached#13381_new#13401_in_alt#13462, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D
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
    Finch.@finch_kernel function kernel_dcdf4785ab8c406981d31c134c40c658_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_dcdf4785ab8c406981d31c134c40c658(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_dcdf4785ab8c406981d31c134c40c658_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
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

# block kernel 77
# arguments: ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13381_new#13401_nnz_count#13449 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13381_new#13401_alt#13446, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #bucket#13377, #delta#13359, #hi#13380, #lo#13379, #start#13360, D, ###D_reached#13381_new#13401_nnz_count#13449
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
    Finch.@finch_kernel function kernel_3fb58146a7924c67a82f11e321907ccb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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

function kernel_3fb58146a7924c67a82f11e321907ccb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_3fb58146a7924c67a82f11e321907ccb_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14)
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

# block kernel 78
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13380 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13366 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13377 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13360 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13381_new#13401_alt#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13381_new#13401 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13363_stored#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13363_stored#13458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13392_alt#13436 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13363 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13361 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13378 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13385 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13381_new#13401_alt#13446, ##D_reached#13381_new#13401, ##G_L#13363_stored#13452, ##G_L#13363_stored#13458, ##active#13392_alt#13436, #G_H#13366, #G_L#13363, #bucket#13377, #condition#13385, #delta#13359, #start#13360, D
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
    Finch.@finch_kernel function kernel_a924b6f2773f46ce85bc60065a2598de_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_a924b6f2773f46ce85bc60065a2598de(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a924b6f2773f46ce85bc60065a2598de_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17)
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

# block kernel 79
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13408 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13396_nnz_count#13466 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#13395, #active#13396, #init_arg#13408, D, G, ##active#13396_nnz_count#13466
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_2b0497b71f004c67abe840d31ac15bbf_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v3 .= Inf
        v6 .= 0
        v4 .= Inf
        for v13 = 1:v7
            let v14 = v0[v13]
                v3[v13] <<Finch.initwrite(Inf)>>= v14
                v6[] += !isequal(v14,Inf)
                v4[v13] <<Finch.initwrite(Inf)>>= v14
            end
        end
        v5[] := finch_size(v1,0)
        return v4,v3,v5,v0,v2,v6
    end
end)

function kernel_2b0497b71f004c67abe840d31ac15bbf(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_2b0497b71f004c67abe840d31ac15bbf_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 80
# arguments: #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13406 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13464 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_new_new#13405, #D_prev#13395, #active#13396, #changed#13406, #init_arg#13464, D, G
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

# block kernel 81
# arguments: #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13406 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_in_dense#13465 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#13475 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#13396_alt#13463, ##active#13396_in_dense#13465, #D_new_new#13405, #D_prev#13395, #active#13396, #changed#13406, #init_arg#13475, D, G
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

# block kernel 82
# arguments: ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_in_dense#13465 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13406 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_in_dense#13465, #D_new_new#13405, #D_prev#13395, #active#13396, #changed#13406, D, G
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

# block kernel 83
# arguments: ##active#13396_stored#13479 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_est#13481 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13405_use_dense#13478 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_use_dense#13478, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 84
# arguments: #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_nnz_count#13477 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13405_alt#13474, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G, ##D_new_new#13405_nnz_count#13477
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

# block kernel 85
# arguments: ##D_new_new#13405_stored#13482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_use_dense#13478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13405_to_sparse#13483 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_to_sparse#13483, ##D_new_new#13405_use_dense#13478, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 86
# arguments: #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_use_dense#13478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_use_dense#13478, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 87
# arguments: #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_use_dense#13478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_use_dense#13478, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 88
# arguments: ##D_new_new#13405_use_dense#13478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 89
# arguments: ###active#13396_alt#13463_stored#13485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_est#13487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13405_use_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_use_dense#13484, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 90
# arguments: ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_nnz_count#13477 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13405_alt#13474, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G, ##D_new_new#13405_nnz_count#13477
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

# block kernel 91
# arguments: ##D_new_new#13405_stored#13488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_use_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13405_to_sparse#13489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_to_sparse#13489, ##D_new_new#13405_use_dense#13484, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
# reuses kernel_50c8b994ca934efdae25f8dfb7316ae7

# block kernel 92
# arguments: #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_use_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_use_dense#13484, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
# reuses kernel_65ce8d4e539740ee9c37e1ec056675df

# block kernel 93
# arguments: ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_use_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_use_dense#13484, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 94
# arguments: ##D_new_new#13405_use_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
# reuses kernel_f3b4ad4eb052424f91429d6db9621e13

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 96
# arguments: #D_stored#13468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13405_stored#13469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_est#13470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 97
# arguments: #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13396_nnz_count#13466 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G, ##active#13396_nnz_count#13466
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

# block kernel 98
# arguments: ##active#13396_stored#13471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_to_sparse#13472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_to_sparse#13472, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 99
# arguments: #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 100
# arguments: #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 101
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 102
# arguments: #D_stored#13468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13405_stored#13469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_est#13470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
# reuses kernel_ec2954809707413cabffa8df3e14cf46

# block kernel 103
# arguments: ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13396_nnz_count#13466 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G, ##active#13396_nnz_count#13466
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

# block kernel 104
# arguments: ##active#13396_stored#13471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_to_sparse#13472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_to_sparse#13472, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
# reuses kernel_5330e131ad244dd2b861113aa37770ed

# block kernel 105
# arguments: #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
# reuses kernel_542695b1240c4f38b5b7b93e2ec342b6

# block kernel 106
# arguments: ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 107
# arguments: ##active#13396_use_dense#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13396_in_dense#13465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_in_dense#13465, ##active#13396_use_dense#13467, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, D, G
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

# block kernel 108
# arguments: #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13396_in_dense#13465 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_in_dense#13465, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, #changed#13406, D, G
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

# block kernel 109
# arguments: ##active#13396_alt#13463 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13395 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_alt#13474 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13396_in_dense#13465 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13405 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13396 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_alt#13474, ##D_new_new#13405_in_dense#13476, ##active#13396_alt#13463, ##active#13396_in_dense#13465, #D_new_new#13405, #D_prev#13395, #G_stored#13480, #G_stored#13486, #active#13396, #changed#13406, D, G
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

# block kernel 110
# arguments: ##active#13396_in_dense#13465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13396_in_alt#13473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_in_dense#13476, ##active#13396_in_alt#13473, D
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

# block kernel 111
# arguments: ##D_new_new#13405_in_dense#13476 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13405_in_alt#13490 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13405_in_alt#13490, D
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
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local _init_arg_13357, D, _init_arg_13358, D_new, _ok_13387, _condition_13388, _delta_13359, _start_13360, _init_arg_13362, _D_bucket_13361, _ok_13369, _condition_13386, _init_arg_13375, _D_reached_13374, _bucket_13370, _remaining_13371, _condition_13376, _init_arg_13399, _active_13390, __active_13390_nnz_count_13412, _init_arg_13400, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_nnz_count_13422, _init_arg_13410, __active_13390_alt_13409, _init_arg_13420, ___D_reached_13374_new_13397_alt_13419, _G_stored_13425, _G_stored_13431, _lo_13372, _hi_13373, __D_bucket_13361_prev_13389, _changed_13398, __active_13390_in_dense_13411, ___D_reached_13374_new_13397_in_dense_13421, __active_13390_stored_13424, ___D_reached_13374_new_13397_est_13426, ___D_reached_13374_new_13397_use_dense_13423, ___D_reached_13374_new_13397_stored_13427, ___D_reached_13374_new_13397_to_sparse_13428, ___active_13390_alt_13409_stored_13430, ___D_reached_13374_new_13397_est_13432, ___D_reached_13374_new_13397_use_dense_13429, ___D_reached_13374_new_13397_stored_13433, ___D_reached_13374_new_13397_to_sparse_13434, ___D_reached_13374_new_13397_stored_13414, __active_13390_est_13415, __active_13390_use_dense_13413, __active_13390_stored_13416, __active_13390_to_sparse_13417, __active_13390_in_alt_13418, ___D_reached_13374_new_13397_in_alt_13435, _G_L_13363, _G_H_13366, _init_arg_13382, _D_reached_13381, _bucket_13377, _remaining_13378, _condition_13385, _init_arg_13403, _active_13392, __active_13392_nnz_count_13439, _init_arg_13404, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_nnz_count_13449, _init_arg_13437, __active_13392_alt_13436, _init_arg_13447, ___D_reached_13381_new_13401_alt_13446, __G_L_13363_stored_13452, __G_L_13363_stored_13458, _lo_13379, _hi_13380, __D_bucket_13361_prev_13391, _changed_13402, __active_13392_in_dense_13438, ___D_reached_13381_new_13401_in_dense_13448, __active_13392_stored_13451, ___D_reached_13381_new_13401_est_13453, ___D_reached_13381_new_13401_use_dense_13450, ___D_reached_13381_new_13401_stored_13454, ___D_reached_13381_new_13401_to_sparse_13455, ___active_13392_alt_13436_stored_13457, ___D_reached_13381_new_13401_est_13459, ___D_reached_13381_new_13401_use_dense_13456, ___D_reached_13381_new_13401_stored_13460, ___D_reached_13381_new_13401_to_sparse_13461, ___D_reached_13381_new_13401_stored_13441, __active_13392_est_13442, __active_13392_use_dense_13440, __active_13392_stored_13443, __active_13392_to_sparse_13444, __active_13392_in_alt_13445, ___D_reached_13381_new_13401_in_alt_13462, _D_reached_heavy_13383, _active_13396, _D_prev_13395, _init_arg_13408, __active_13396_nnz_count_13466, _D_new_new_13405, __D_new_new_13405_nnz_count_13477, _changed_13406, _init_arg_13464, __active_13396_alt_13463, __active_13396_in_dense_13465, _init_arg_13475, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, _G_stored_13480, _G_stored_13486, __active_13396_stored_13479, __D_new_new_13405_est_13481, __D_new_new_13405_use_dense_13478, __D_new_new_13405_stored_13482, __D_new_new_13405_to_sparse_13483, ___active_13396_alt_13463_stored_13485, __D_new_new_13405_est_13487, __D_new_new_13405_use_dense_13484, __D_new_new_13405_stored_13488, __D_new_new_13405_to_sparse_13489, _D_stored_13468, __D_new_new_13405_stored_13469, __active_13396_est_13470, __active_13396_use_dense_13467, __active_13396_stored_13471, __active_13396_to_sparse_13472, __active_13396_in_alt_13473, __D_new_new_13405_in_alt_13490
    glam_args = (G, source, )
    _init_arg_13357 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_13357, G, source, ) = kernel_f006b28c69d94a37a9a4527bd3417722(G, source, _init_arg_13357)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13357[]))), Int(_init_arg_13357[])))
    _init_arg_13357 = glam_release!(_init_arg_13357, glam_args)
    _init_arg_13358 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_13358, D, G, source, ) = kernel_79a45dcad3d346b3979d07c192b035f2(G, D, source, _init_arg_13358)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13358[]))), Int(_init_arg_13358[])))
    _init_arg_13358 = glam_release!(_init_arg_13358, glam_args)
    _ok_13387 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_13388 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_13388, D, D_new, G, ) = kernel_e4523a2b0ea4467daf0918c8ca43ac06(D, source, G, D_new, _ok_13387, _condition_13388, finch_size(G, 0), finch_size(G, 1))
    _ok_13387 = glam_release!(_ok_13387, glam_args)
    if _condition_13388[]
        _condition_13388 = glam_release!(_condition_13388, glam_args)
        _delta_13359 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_13360 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _init_arg_13362 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_13359, _init_arg_13362, _start_13360, D, G, ) = kernel_108ba851b1ff4e8fa81d42ec24ad5116(D, G, _delta_13359, _start_13360, _init_arg_13362, finch_size(D, 0))
        D_new = glam_release!(D_new, glam_args)
        _D_bucket_13361 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13362[]))), Int(_init_arg_13362[])))
        _init_arg_13362 = glam_release!(_init_arg_13362, glam_args)
        _ok_13369 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_13386 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_bucket_13361, _condition_13386, _delta_13359, _start_13360, D, G, ) = kernel_006f9e62e4e649b1911b2c426f52c239(G, _delta_13359, _D_bucket_13361, _start_13360, D, _ok_13369, _condition_13386, finch_size(G, 0), finch_size(G, 1))
        _ok_13369 = glam_release!(_ok_13369, glam_args)
        if _condition_13386[]
            _condition_13386 = glam_release!(_condition_13386, glam_args)
            _init_arg_13375 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_13361, _delta_13359, _init_arg_13375, _start_13360, D, G, ) = kernel_ff83ec393f134e448db0739021c9927c(D, _D_bucket_13361, _delta_13359, _start_13360, G, _init_arg_13375)
            _D_reached_13374 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13375[]))), Int(_init_arg_13375[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13375[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13375 = glam_release!(_init_arg_13375, glam_args)
            _bucket_13370 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_13371 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_13376 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_13399 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_13374, _bucket_13370, _condition_13376, _delta_13359, _init_arg_13399, _start_13360, D, G, ) = kernel_5b2be2f537644206b9b6d5576eaf7f1e(_D_bucket_13361, _D_reached_13374, _delta_13359, _start_13360, D, G, _bucket_13370, _remaining_13371, _condition_13376, _init_arg_13399)
            _D_bucket_13361 = glam_release!(_D_bucket_13361, glam_args)
            _remaining_13371 = glam_release!(_remaining_13371, glam_args)
            _active_13390 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13399[]))), Int(_init_arg_13399[])))
            _init_arg_13399 = glam_release!(_init_arg_13399, glam_args)
            __active_13390_nnz_count_13412 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13390_nnz_count_13412 = glam_release!(__active_13390_nnz_count_13412, glam_args)
            _init_arg_13400 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_active_13390, _bucket_13370, _condition_13376, _delta_13359, _init_arg_13400, _start_13360, D, G, ) = kernel_acdcd30db010408c9f08f219f0aaa617(_D_reached_13374, _active_13390, _bucket_13370, _condition_13376, _delta_13359, _start_13360, D, G, _init_arg_13400)
            _D_reached_13374 = glam_release!(_D_reached_13374, glam_args)
            __D_reached_13374_new_13397 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13400[]))), Int(_init_arg_13400[])))
            _init_arg_13400 = glam_release!(_init_arg_13400, glam_args)
            ___D_reached_13374_new_13397_nnz_count_13422 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_13410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_13374_new_13397, _bucket_13370, _condition_13376, _delta_13359, _init_arg_13410, _start_13360, D, G, ) = kernel_86f959eb18d54212a2d038612a0d3547(_active_13390, __D_reached_13374_new_13397, _bucket_13370, _condition_13376, _delta_13359, _start_13360, D, G, _init_arg_13410)
            _active_13390 = glam_release!(_active_13390, glam_args)
            __active_13390_alt_13409 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13410[]))), Int(_init_arg_13410[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13410[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13410 = glam_release!(_init_arg_13410, glam_args)
            _init_arg_13420 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_13374_new_13397, __active_13390_alt_13409, _bucket_13370, _condition_13376, _delta_13359, _init_arg_13420, _start_13360, D, G, ) = kernel_fd0d87d6e2604aab8e3999e077926e90(__D_reached_13374_new_13397, __active_13390_alt_13409, _bucket_13370, _condition_13376, _delta_13359, _start_13360, D, G, _init_arg_13420)
            ___D_reached_13374_new_13397_alt_13419 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13420[]))), Int(_init_arg_13420[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13420[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13420 = glam_release!(_init_arg_13420, glam_args)
            _G_stored_13425 = glam_dimension_size(G, 1)
            _G_stored_13431 = glam_dimension_size(G, 1)
            while _condition_13376[]
                _condition_13376 = glam_release!(_condition_13376, glam_args)
                _lo_13372 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_13373 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_13390 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13361_prev_13389 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_13398 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13390_in_dense_13411 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_13374_new_13397_in_dense_13421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13390_nnz_count_13412 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_in_dense_13411, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _changed_13398, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_nnz_count_13412, ) = kernel_ae1a0948b2cf482e95e84c007243f324(_start_13360, _bucket_13370, _delta_13359, D, ___D_reached_13374_new_13397_alt_13419, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, G, _lo_13372, _hi_13373, _active_13390, __D_bucket_13361_prev_13389, _changed_13398, __active_13390_in_dense_13411, ___D_reached_13374_new_13397_in_dense_13421, __active_13390_nnz_count_13412, finch_size(D, 0))
                while _changed_13398[]
                    _changed_13398 = glam_release!(_changed_13398, glam_args)
                    ___D_reached_13374_new_13397_in_dense_13421 = glam_release!(___D_reached_13374_new_13397_in_dense_13421, glam_args)
                    if __active_13390_in_dense_13411[]
                        __active_13390_in_dense_13411 = glam_release!(__active_13390_in_dense_13411, glam_args)
                        __active_13390_stored_13424 = glam_nnz(_active_13390, __active_13390_nnz_count_13412, 0)
                        ___D_reached_13374_new_13397_est_13426 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_13374_new_13397_use_dense_13423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_use_dense_13423, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_1190f529a4e84817bcdcc1b92bb42c90(__active_13390_stored_13424, G, _G_stored_13425, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __active_13390_alt_13409, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, ___D_reached_13374_new_13397_est_13426, ___D_reached_13374_new_13397_use_dense_13423)
                        ___D_reached_13374_new_13397_est_13426 = glam_release!(___D_reached_13374_new_13397_est_13426, glam_args)
                        __active_13390_stored_13424 = glam_release!(__active_13390_stored_13424, glam_args)
                        if ___D_reached_13374_new_13397_use_dense_13423[]
                            ___D_reached_13374_new_13397_nnz_count_13422 = glam_release!(___D_reached_13374_new_13397_nnz_count_13422, glam_args)
                            __D_reached_13374_new_13397 = glam_release!(__D_reached_13374_new_13397, glam_args)
                            __D_reached_13374_new_13397 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_13374_new_13397_nnz_count_13422 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ___D_reached_13374_new_13397_nnz_count_13422, ) = kernel_f7a65fb8e57b46e7baeab7090a9d6e23(_active_13390, G, ___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_nnz_count_13422, finch_size(_active_13390, 0), finch_size(G, 1))
                            ___D_reached_13374_new_13397_use_dense_13423 = glam_release!(___D_reached_13374_new_13397_use_dense_13423, glam_args)
                            ___D_reached_13374_new_13397_stored_13427 = glam_nnz(__D_reached_13374_new_13397, ___D_reached_13374_new_13397_nnz_count_13422, 0)
                            ___D_reached_13374_new_13397_use_dense_13423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_13374_new_13397_to_sparse_13428 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_to_sparse_13428, ___D_reached_13374_new_13397_use_dense_13423, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_07131a1d9e90488186700a7d7b675378(___D_reached_13374_new_13397_stored_13427, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ___D_reached_13374_new_13397_use_dense_13423, ___D_reached_13374_new_13397_to_sparse_13428)
                            ___D_reached_13374_new_13397_stored_13427 = glam_release!(___D_reached_13374_new_13397_stored_13427, glam_args)
                            if ___D_reached_13374_new_13397_to_sparse_13428[]
                                ___D_reached_13374_new_13397_to_sparse_13428 = glam_release!(___D_reached_13374_new_13397_to_sparse_13428, glam_args)
                                ___D_reached_13374_new_13397_alt_13419 = glam_release!(___D_reached_13374_new_13397_alt_13419, glam_args)
                                ___D_reached_13374_new_13397_alt_13419 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13374_new_13397, 0), ))
                                (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_use_dense_13423, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_cf8143794d174260a2cd4e7961b0d39b(__D_reached_13374_new_13397, ___D_reached_13374_new_13397_use_dense_13423, __D_bucket_13361_prev_13389, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ___D_reached_13374_new_13397_alt_13419, finch_size(__D_reached_13374_new_13397, 0))
                            else
                                ___D_reached_13374_new_13397_to_sparse_13428 = glam_release!(___D_reached_13374_new_13397_to_sparse_13428, glam_args)
                            end
                        else
                            ___D_reached_13374_new_13397_alt_13419 = glam_release!(___D_reached_13374_new_13397_alt_13419, glam_args)
                            ___D_reached_13374_new_13397_alt_13419 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_use_dense_13423, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_2afaa9185582415dabff6f6a47e173f5(_active_13390, G, ___D_reached_13374_new_13397_use_dense_13423, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, ___D_reached_13374_new_13397_alt_13419, finch_size(_active_13390, 0), finch_size(G, 1))
                        end
                        ___D_reached_13374_new_13397_in_dense_13421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_87bbdb266f1a450fa08fa71375697e51(___D_reached_13374_new_13397_use_dense_13423, ___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ___D_reached_13374_new_13397_in_dense_13421)
                        ___D_reached_13374_new_13397_use_dense_13423 = glam_release!(___D_reached_13374_new_13397_use_dense_13423, glam_args)
                    else
                        __active_13390_in_dense_13411 = glam_release!(__active_13390_in_dense_13411, glam_args)
                        ___active_13390_alt_13409_stored_13430 = glam_dimension_size(__active_13390_alt_13409, 0)
                        ___D_reached_13374_new_13397_est_13432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_13374_new_13397_use_dense_13429 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_use_dense_13429, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_334fcf4322bf43b49a3c30d1ca68afe5(___active_13390_alt_13409_stored_13430, G, _G_stored_13431, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __active_13390_alt_13409, _G_stored_13425, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, ___D_reached_13374_new_13397_est_13432, ___D_reached_13374_new_13397_use_dense_13429)
                        ___D_reached_13374_new_13397_est_13432 = glam_release!(___D_reached_13374_new_13397_est_13432, glam_args)
                        ___active_13390_alt_13409_stored_13430 = glam_release!(___active_13390_alt_13409_stored_13430, glam_args)
                        if ___D_reached_13374_new_13397_use_dense_13429[]
                            ___D_reached_13374_new_13397_nnz_count_13422 = glam_release!(___D_reached_13374_new_13397_nnz_count_13422, glam_args)
                            __D_reached_13374_new_13397 = glam_release!(__D_reached_13374_new_13397, glam_args)
                            __D_reached_13374_new_13397 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_13374_new_13397_nnz_count_13422 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ___D_reached_13374_new_13397_nnz_count_13422, ) = kernel_43385e9a9fd648da8d6e19709755781b(__active_13390_alt_13409, G, ___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_nnz_count_13422, finch_size(__active_13390_alt_13409, 0), finch_size(G, 1))
                            ___D_reached_13374_new_13397_use_dense_13429 = glam_release!(___D_reached_13374_new_13397_use_dense_13429, glam_args)
                            ___D_reached_13374_new_13397_stored_13433 = glam_nnz(__D_reached_13374_new_13397, ___D_reached_13374_new_13397_nnz_count_13422, 0)
                            ___D_reached_13374_new_13397_use_dense_13429 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_13374_new_13397_to_sparse_13434 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_to_sparse_13434, ___D_reached_13374_new_13397_use_dense_13429, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_07131a1d9e90488186700a7d7b675378(___D_reached_13374_new_13397_stored_13433, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ___D_reached_13374_new_13397_use_dense_13429, ___D_reached_13374_new_13397_to_sparse_13434)
                            ___D_reached_13374_new_13397_stored_13433 = glam_release!(___D_reached_13374_new_13397_stored_13433, glam_args)
                            if ___D_reached_13374_new_13397_to_sparse_13434[]
                                ___D_reached_13374_new_13397_to_sparse_13434 = glam_release!(___D_reached_13374_new_13397_to_sparse_13434, glam_args)
                                ___D_reached_13374_new_13397_alt_13419 = glam_release!(___D_reached_13374_new_13397_alt_13419, glam_args)
                                ___D_reached_13374_new_13397_alt_13419 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13374_new_13397, 0), ))
                                (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_use_dense_13429, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_cf8143794d174260a2cd4e7961b0d39b(__D_reached_13374_new_13397, ___D_reached_13374_new_13397_use_dense_13429, __D_bucket_13361_prev_13389, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ___D_reached_13374_new_13397_alt_13419, finch_size(__D_reached_13374_new_13397, 0))
                            else
                                ___D_reached_13374_new_13397_to_sparse_13434 = glam_release!(___D_reached_13374_new_13397_to_sparse_13434, glam_args)
                            end
                        else
                            ___D_reached_13374_new_13397_alt_13419 = glam_release!(___D_reached_13374_new_13397_alt_13419, glam_args)
                            ___D_reached_13374_new_13397_alt_13419 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_use_dense_13429, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_d2956c44d3454649bdb6117465bd8f46(__active_13390_alt_13409, G, ___D_reached_13374_new_13397_use_dense_13429, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, ___D_reached_13374_new_13397_alt_13419, finch_size(__active_13390_alt_13409, 0), finch_size(G, 1))
                        end
                        ___D_reached_13374_new_13397_in_dense_13421 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_87bbdb266f1a450fa08fa71375697e51(___D_reached_13374_new_13397_use_dense_13429, ___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ___D_reached_13374_new_13397_in_dense_13421)
                        ___D_reached_13374_new_13397_use_dense_13429 = glam_release!(___D_reached_13374_new_13397_use_dense_13429, glam_args)
                    end
                    if ___D_reached_13374_new_13397_in_dense_13421[]
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_1381cebdbcf149fc96890ce20e1a5d8b(D, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, G, finch_size(D, 0))
                        ___D_reached_13374_new_13397_stored_13414 = glam_nnz(__D_reached_13374_new_13397, ___D_reached_13374_new_13397_nnz_count_13422, 0)
                        __active_13390_est_13415 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_13390_use_dense_13413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_b31527a27e61467b9311941293e0bce0(___D_reached_13374_new_13397_stored_13414, _active_13390, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_est_13415, __active_13390_use_dense_13413)
                        ___D_reached_13374_new_13397_stored_13414 = glam_release!(___D_reached_13374_new_13397_stored_13414, glam_args)
                        __active_13390_est_13415 = glam_release!(__active_13390_est_13415, glam_args)
                        if __active_13390_use_dense_13413[]
                            __active_13390_nnz_count_13412 = glam_release!(__active_13390_nnz_count_13412, glam_args)
                            _active_13390 = glam_release!(_active_13390, glam_args)
                            _active_13390 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13374_new_13397, 0), ))
                            __active_13390_nnz_count_13412 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_nnz_count_13412, ) = kernel_6491fd98ed43429fb9f162af0f00aa75(__D_reached_13374_new_13397, __D_bucket_13361_prev_13389, D, _lo_13372, _hi_13373, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, G, _active_13390, __active_13390_nnz_count_13412, finch_size(__D_reached_13374_new_13397, 0))
                            __active_13390_use_dense_13413 = glam_release!(__active_13390_use_dense_13413, glam_args)
                            __active_13390_stored_13416 = glam_nnz(_active_13390, __active_13390_nnz_count_13412, 0)
                            __active_13390_use_dense_13413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_13390_to_sparse_13417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_to_sparse_13417, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_f1e1019cf37c4b46845716ea9e7371af(__active_13390_stored_13416, _active_13390, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_use_dense_13413, __active_13390_to_sparse_13417)
                            __active_13390_stored_13416 = glam_release!(__active_13390_stored_13416, glam_args)
                            if __active_13390_to_sparse_13417[]
                                __active_13390_to_sparse_13417 = glam_release!(__active_13390_to_sparse_13417, glam_args)
                                __active_13390_alt_13409 = glam_release!(__active_13390_alt_13409, glam_args)
                                __active_13390_alt_13409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13390, 0), ))
                                (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_52f0d68d5c484c0697e1492790431fb0(_active_13390, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_alt_13409, finch_size(_active_13390, 0))
                            else
                                __active_13390_to_sparse_13417 = glam_release!(__active_13390_to_sparse_13417, glam_args)
                            end
                        else
                            __active_13390_alt_13409 = glam_release!(__active_13390_alt_13409, glam_args)
                            __active_13390_alt_13409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13374_new_13397, 0), ))
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_46246b07912d4a98a7bc26edd1624a33(__D_reached_13374_new_13397, __D_bucket_13361_prev_13389, D, _lo_13372, _hi_13373, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _start_13360, G, __active_13390_alt_13409, finch_size(__D_reached_13374_new_13397, 0))
                        end
                    else
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_b2f8307773b344a2b77d29c561de9f63(D, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, G, finch_size(D, 0))
                        ___D_reached_13374_new_13397_stored_13414 = glam_dimension_size(___D_reached_13374_new_13397_alt_13419, 0)
                        __active_13390_est_13415 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_13390_use_dense_13413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_b31527a27e61467b9311941293e0bce0(___D_reached_13374_new_13397_stored_13414, _active_13390, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_est_13415, __active_13390_use_dense_13413)
                        ___D_reached_13374_new_13397_stored_13414 = glam_release!(___D_reached_13374_new_13397_stored_13414, glam_args)
                        __active_13390_est_13415 = glam_release!(__active_13390_est_13415, glam_args)
                        if __active_13390_use_dense_13413[]
                            __active_13390_nnz_count_13412 = glam_release!(__active_13390_nnz_count_13412, glam_args)
                            _active_13390 = glam_release!(_active_13390, glam_args)
                            _active_13390 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13374_new_13397_alt_13419, 0), ))
                            __active_13390_nnz_count_13412 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_nnz_count_13412, ) = kernel_aefd5382f096419aabe230c9f3215295(___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, D, _lo_13372, _hi_13373, ___D_reached_13374_new_13397_in_dense_13421, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, G, _active_13390, __active_13390_nnz_count_13412, finch_size(___D_reached_13374_new_13397_alt_13419, 0))
                            __active_13390_use_dense_13413 = glam_release!(__active_13390_use_dense_13413, glam_args)
                            __active_13390_stored_13416 = glam_nnz(_active_13390, __active_13390_nnz_count_13412, 0)
                            __active_13390_use_dense_13413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_13390_to_sparse_13417 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_to_sparse_13417, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_f1e1019cf37c4b46845716ea9e7371af(__active_13390_stored_13416, _active_13390, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_use_dense_13413, __active_13390_to_sparse_13417)
                            __active_13390_stored_13416 = glam_release!(__active_13390_stored_13416, glam_args)
                            if __active_13390_to_sparse_13417[]
                                __active_13390_to_sparse_13417 = glam_release!(__active_13390_to_sparse_13417, glam_args)
                                __active_13390_alt_13409 = glam_release!(__active_13390_alt_13409, glam_args)
                                __active_13390_alt_13409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13390, 0), ))
                                (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_52f0d68d5c484c0697e1492790431fb0(_active_13390, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_alt_13409, finch_size(_active_13390, 0))
                            else
                                __active_13390_to_sparse_13417 = glam_release!(__active_13390_to_sparse_13417, glam_args)
                            end
                        else
                            __active_13390_alt_13409 = glam_release!(__active_13390_alt_13409, glam_args)
                            __active_13390_alt_13409 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_13374_new_13397_alt_13419, 0), ))
                            (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_5fc499f3fe8044bc9f11f23982b21a54(___D_reached_13374_new_13397_alt_13419, __D_bucket_13361_prev_13389, D, _lo_13372, _hi_13373, ___D_reached_13374_new_13397_in_dense_13421, __D_reached_13374_new_13397, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _start_13360, G, __active_13390_alt_13409, finch_size(___D_reached_13374_new_13397_alt_13419, 0))
                        end
                    end
                    __active_13390_in_dense_13411 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_in_dense_13411, __active_13390_use_dense_13413, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_8229f246dd1345f69b671ac5fec873aa(__active_13390_use_dense_13413, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, __active_13390_in_dense_13411)
                    if __active_13390_use_dense_13413[]
                        __active_13390_use_dense_13413 = glam_release!(__active_13390_use_dense_13413, glam_args)
                        _changed_13398 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_in_dense_13411, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _changed_13398, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_3d2221afbd724c6d8fc03831a613375c(_active_13390, D, _lo_13372, _hi_13373, __D_bucket_13361_prev_13389, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_in_dense_13411, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, G, _changed_13398, finch_size(_active_13390, 0))
                    else
                        __active_13390_use_dense_13413 = glam_release!(__active_13390_use_dense_13413, glam_args)
                        _changed_13398 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_bucket_13361_prev_13389, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_in_dense_13411, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _changed_13398, _delta_13359, _hi_13373, _lo_13372, _start_13360, D, G, ) = kernel_8df62729c88b46cdb949b136ca9a05b6(__active_13390_alt_13409, D, _lo_13372, _hi_13373, __D_bucket_13361_prev_13389, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_reached_13374_new_13397, __active_13390_in_dense_13411, _G_stored_13425, _G_stored_13431, _active_13390, _bucket_13370, _delta_13359, _start_13360, G, _changed_13398, finch_size(__active_13390_alt_13409, 0))
                    end
                end
                _changed_13398 = glam_release!(_changed_13398, glam_args)
                __active_13390_in_alt_13418 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_reached_13374_new_13397, __active_13390_alt_13409, __active_13390_in_alt_13418, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, D, G, ) = kernel_e316630c819c4ec291aedbd1870fec83(__active_13390_in_dense_13411, ___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_dense_13421, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, D, G, __active_13390_in_alt_13418)
                __D_bucket_13361_prev_13389 = glam_release!(__D_bucket_13361_prev_13389, glam_args)
                __active_13390_in_dense_13411 = glam_release!(__active_13390_in_dense_13411, glam_args)
                __active_13390_nnz_count_13412 = glam_release!(__active_13390_nnz_count_13412, glam_args)
                _active_13390 = glam_release!(_active_13390, glam_args)
                _hi_13373 = glam_release!(_hi_13373, glam_args)
                _lo_13372 = glam_release!(_lo_13372, glam_args)
                if __active_13390_in_alt_13418[]
                    __active_13390_in_alt_13418 = glam_release!(__active_13390_in_alt_13418, glam_args)
                else
                    __active_13390_in_alt_13418 = glam_release!(__active_13390_in_alt_13418, glam_args)
                end
                ___D_reached_13374_new_13397_in_alt_13435 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_13374_new_13397_alt_13419, ___D_reached_13374_new_13397_in_alt_13435, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, D, G, ) = kernel_7bd772a3f5454bcfa9e4b2c6892e5479(___D_reached_13374_new_13397_in_dense_13421, ___D_reached_13374_new_13397_alt_13419, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, D, G, ___D_reached_13374_new_13397_in_alt_13435)
                ___D_reached_13374_new_13397_in_dense_13421 = glam_release!(___D_reached_13374_new_13397_in_dense_13421, glam_args)
                if ___D_reached_13374_new_13397_in_alt_13435[]
                    ___D_reached_13374_new_13397_in_alt_13435 = glam_release!(___D_reached_13374_new_13397_in_alt_13435, glam_args)
                    ___D_reached_13374_new_13397_nnz_count_13422 = glam_release!(___D_reached_13374_new_13397_nnz_count_13422, glam_args)
                    __D_reached_13374_new_13397 = glam_release!(__D_reached_13374_new_13397, glam_args)
                    __D_reached_13374_new_13397 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13374_new_13397_alt_13419, 0), ))
                    ___D_reached_13374_new_13397_nnz_count_13422 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_13374_new_13397_alt_13419, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, D, G, ___D_reached_13374_new_13397_nnz_count_13422, ) = kernel_213957e931504f0ea014787e845887f0(___D_reached_13374_new_13397_alt_13419, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _delta_13359, _start_13360, D, G, __D_reached_13374_new_13397, ___D_reached_13374_new_13397_nnz_count_13422, finch_size(___D_reached_13374_new_13397_alt_13419, 0))
                else
                    ___D_reached_13374_new_13397_in_alt_13435 = glam_release!(___D_reached_13374_new_13397_in_alt_13435, glam_args)
                end
                _remaining_13371 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13376 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_13374_new_13397_alt_13419, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, _bucket_13370, _condition_13376, _delta_13359, _start_13360, D, G, ) = kernel_35240a4c0e2f45cfa42431cc4ea46a0f(_bucket_13370, D, _start_13360, _delta_13359, ___D_reached_13374_new_13397_alt_13419, __D_reached_13374_new_13397, __active_13390_alt_13409, _G_stored_13425, _G_stored_13431, G, _remaining_13371, _condition_13376, finch_size(D, 0))
                _remaining_13371 = glam_release!(_remaining_13371, glam_args)
            end
            _condition_13376 = glam_release!(_condition_13376, glam_args)
            ___D_reached_13374_new_13397_alt_13419 = glam_release!(___D_reached_13374_new_13397_alt_13419, glam_args)
            ___D_reached_13374_new_13397_nnz_count_13422 = glam_release!(___D_reached_13374_new_13397_nnz_count_13422, glam_args)
            __D_reached_13374_new_13397 = glam_release!(__D_reached_13374_new_13397, glam_args)
            __active_13390_alt_13409 = glam_release!(__active_13390_alt_13409, glam_args)
            _G_stored_13425 = glam_release!(_G_stored_13425, glam_args)
            _G_stored_13431 = glam_release!(_G_stored_13431, glam_args)
            _bucket_13370 = glam_release!(_bucket_13370, glam_args)
            _delta_13359 = glam_release!(_delta_13359, glam_args)
            _start_13360 = glam_release!(_start_13360, glam_args)
        else
            _condition_13386 = glam_release!(_condition_13386, glam_args)
            _G_L_13363 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13366 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _init_arg_13382 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_13361, _G_H_13366, _G_L_13363, _delta_13359, _init_arg_13382, _start_13360, D, ) = kernel_103ecc927a204941a23eda633ff5a948(_delta_13359, G, D, _D_bucket_13361, _start_13360, _G_L_13363, _G_H_13366, _init_arg_13382, finch_size(G, 0), finch_size(G, 1))
            _D_reached_13381 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13382[]))), Int(_init_arg_13382[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13382[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13382 = glam_release!(_init_arg_13382, glam_args)
            _bucket_13377 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_13378 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_13385 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _init_arg_13403 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_13381, _G_H_13366, _G_L_13363, _bucket_13377, _condition_13385, _delta_13359, _init_arg_13403, _start_13360, D, ) = kernel_4800a82c0bfb457d8758af1eab1ffc74(_D_bucket_13361, _D_reached_13381, _G_H_13366, _G_L_13363, _delta_13359, _start_13360, D, _bucket_13377, _remaining_13378, _condition_13385, _init_arg_13403)
            _D_bucket_13361 = glam_release!(_D_bucket_13361, glam_args)
            _remaining_13378 = glam_release!(_remaining_13378, glam_args)
            _active_13392 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13403[]))), Int(_init_arg_13403[])))
            _init_arg_13403 = glam_release!(_init_arg_13403, glam_args)
            __active_13392_nnz_count_13439 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13392_nnz_count_13439 = glam_release!(__active_13392_nnz_count_13439, glam_args)
            _init_arg_13404 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _condition_13385, _delta_13359, _init_arg_13404, _start_13360, D, ) = kernel_e9c55cf92cc649668ddd5eebad956773(_D_reached_13381, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _condition_13385, _delta_13359, _start_13360, D, _init_arg_13404)
            _D_reached_13381 = glam_release!(_D_reached_13381, glam_args)
            __D_reached_13381_new_13401 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13404[]))), Int(_init_arg_13404[])))
            _init_arg_13404 = glam_release!(_init_arg_13404, glam_args)
            ___D_reached_13381_new_13401_nnz_count_13449 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_13437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_13381_new_13401, _G_H_13366, _G_L_13363, _bucket_13377, _condition_13385, _delta_13359, _init_arg_13437, _start_13360, D, ) = kernel_c045637b8754443dbabe0d50d72d3f54(_active_13392, __D_reached_13381_new_13401, _G_H_13366, _G_L_13363, _bucket_13377, _condition_13385, _delta_13359, _start_13360, D, _init_arg_13437)
            _active_13392 = glam_release!(_active_13392, glam_args)
            __active_13392_alt_13436 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13437[]))), Int(_init_arg_13437[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13437[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13437 = glam_release!(_init_arg_13437, glam_args)
            _init_arg_13447 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_13381_new_13401, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _condition_13385, _delta_13359, _init_arg_13447, _start_13360, D, ) = kernel_ec7450f2b80d41c591b88a1257c04f22(__D_reached_13381_new_13401, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _condition_13385, _delta_13359, _start_13360, D, _init_arg_13447)
            ___D_reached_13381_new_13401_alt_13446 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13447[]))), Int(_init_arg_13447[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13447[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13447 = glam_release!(_init_arg_13447, glam_args)
            __G_L_13363_stored_13452 = glam_dimension_size(_G_L_13363, 1)
            __G_L_13363_stored_13458 = glam_dimension_size(_G_L_13363, 1)
            while _condition_13385[]
                _condition_13385 = glam_release!(_condition_13385, glam_args)
                _lo_13379 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_13380 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_13392 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13361_prev_13391 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_13402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13392_in_dense_13438 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_13381_new_13401_in_dense_13448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13392_nnz_count_13439 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_in_dense_13438, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _changed_13402, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_nnz_count_13439, ) = kernel_d284edd92de5447ebf9623314ac4abfa(_start_13360, _bucket_13377, _delta_13359, D, ___D_reached_13381_new_13401_alt_13446, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _lo_13379, _hi_13380, _active_13392, __D_bucket_13361_prev_13391, _changed_13402, __active_13392_in_dense_13438, ___D_reached_13381_new_13401_in_dense_13448, __active_13392_nnz_count_13439, finch_size(D, 0))
                while _changed_13402[]
                    _changed_13402 = glam_release!(_changed_13402, glam_args)
                    ___D_reached_13381_new_13401_in_dense_13448 = glam_release!(___D_reached_13381_new_13401_in_dense_13448, glam_args)
                    if __active_13392_in_dense_13438[]
                        __active_13392_in_dense_13438 = glam_release!(__active_13392_in_dense_13438, glam_args)
                        __active_13392_stored_13451 = glam_nnz(_active_13392, __active_13392_nnz_count_13439, 0)
                        ___D_reached_13381_new_13401_est_13453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_13381_new_13401_use_dense_13450 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_use_dense_13450, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_07b32c22c0144da7953d4919f253f7eb(__active_13392_stored_13451, _G_L_13363, __G_L_13363_stored_13452, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_est_13453, ___D_reached_13381_new_13401_use_dense_13450)
                        ___D_reached_13381_new_13401_est_13453 = glam_release!(___D_reached_13381_new_13401_est_13453, glam_args)
                        __active_13392_stored_13451 = glam_release!(__active_13392_stored_13451, glam_args)
                        if ___D_reached_13381_new_13401_use_dense_13450[]
                            ___D_reached_13381_new_13401_nnz_count_13449 = glam_release!(___D_reached_13381_new_13401_nnz_count_13449, glam_args)
                            __D_reached_13381_new_13401 = glam_release!(__D_reached_13381_new_13401, glam_args)
                            __D_reached_13381_new_13401 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13363, 1), ))
                            ___D_reached_13381_new_13401_nnz_count_13449 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_nnz_count_13449, ) = kernel_ca2767d6388e4bffbc3099bdb819c0ac(_active_13392, _G_L_13363, ___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_nnz_count_13449, finch_size(_active_13392, 0), finch_size(_G_L_13363, 1))
                            ___D_reached_13381_new_13401_use_dense_13450 = glam_release!(___D_reached_13381_new_13401_use_dense_13450, glam_args)
                            ___D_reached_13381_new_13401_stored_13454 = glam_nnz(__D_reached_13381_new_13401, ___D_reached_13381_new_13401_nnz_count_13449, 0)
                            ___D_reached_13381_new_13401_use_dense_13450 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_13381_new_13401_to_sparse_13455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_to_sparse_13455, ___D_reached_13381_new_13401_use_dense_13450, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_96e4470ef11a4b5e8f8690def7f7276a(___D_reached_13381_new_13401_stored_13454, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_use_dense_13450, ___D_reached_13381_new_13401_to_sparse_13455)
                            ___D_reached_13381_new_13401_stored_13454 = glam_release!(___D_reached_13381_new_13401_stored_13454, glam_args)
                            if ___D_reached_13381_new_13401_to_sparse_13455[]
                                ___D_reached_13381_new_13401_to_sparse_13455 = glam_release!(___D_reached_13381_new_13401_to_sparse_13455, glam_args)
                                ___D_reached_13381_new_13401_alt_13446 = glam_release!(___D_reached_13381_new_13401_alt_13446, glam_args)
                                ___D_reached_13381_new_13401_alt_13446 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13381_new_13401, 0), ))
                                (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_use_dense_13450, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_fa7fc8a482714c3cbf7ce1f8bb2d819c(__D_reached_13381_new_13401, ___D_reached_13381_new_13401_use_dense_13450, __D_bucket_13361_prev_13391, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_alt_13446, finch_size(__D_reached_13381_new_13401, 0))
                            else
                                ___D_reached_13381_new_13401_to_sparse_13455 = glam_release!(___D_reached_13381_new_13401_to_sparse_13455, glam_args)
                            end
                        else
                            ___D_reached_13381_new_13401_alt_13446 = glam_release!(___D_reached_13381_new_13401_alt_13446, glam_args)
                            ___D_reached_13381_new_13401_alt_13446 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13363, 1), ))
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_use_dense_13450, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_9fc4bfe1e90f4e1a858875a3876e1ec5(_active_13392, _G_L_13363, ___D_reached_13381_new_13401_use_dense_13450, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_alt_13446, finch_size(_active_13392, 0), finch_size(_G_L_13363, 1))
                        end
                        ___D_reached_13381_new_13401_in_dense_13448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_76c6e59babe7438f9105c03bc44ab140(___D_reached_13381_new_13401_use_dense_13450, ___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_in_dense_13448)
                        ___D_reached_13381_new_13401_use_dense_13450 = glam_release!(___D_reached_13381_new_13401_use_dense_13450, glam_args)
                    else
                        __active_13392_in_dense_13438 = glam_release!(__active_13392_in_dense_13438, glam_args)
                        ___active_13392_alt_13436_stored_13457 = glam_dimension_size(__active_13392_alt_13436, 0)
                        ___D_reached_13381_new_13401_est_13459 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_13381_new_13401_use_dense_13456 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_use_dense_13456, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_f9a68e52a7d34fcaae707873c2f467a9(___active_13392_alt_13436_stored_13457, _G_L_13363, __G_L_13363_stored_13458, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __G_L_13363_stored_13452, __active_13392_alt_13436, _G_H_13366, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_est_13459, ___D_reached_13381_new_13401_use_dense_13456)
                        ___D_reached_13381_new_13401_est_13459 = glam_release!(___D_reached_13381_new_13401_est_13459, glam_args)
                        ___active_13392_alt_13436_stored_13457 = glam_release!(___active_13392_alt_13436_stored_13457, glam_args)
                        if ___D_reached_13381_new_13401_use_dense_13456[]
                            ___D_reached_13381_new_13401_nnz_count_13449 = glam_release!(___D_reached_13381_new_13401_nnz_count_13449, glam_args)
                            __D_reached_13381_new_13401 = glam_release!(__D_reached_13381_new_13401, glam_args)
                            __D_reached_13381_new_13401 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13363, 1), ))
                            ___D_reached_13381_new_13401_nnz_count_13449 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_nnz_count_13449, ) = kernel_176ec1d45bb047e19a3d993a4d59639b(__active_13392_alt_13436, _G_L_13363, ___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __G_L_13363_stored_13452, __G_L_13363_stored_13458, _G_H_13366, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_nnz_count_13449, finch_size(__active_13392_alt_13436, 0), finch_size(_G_L_13363, 1))
                            ___D_reached_13381_new_13401_use_dense_13456 = glam_release!(___D_reached_13381_new_13401_use_dense_13456, glam_args)
                            ___D_reached_13381_new_13401_stored_13460 = glam_nnz(__D_reached_13381_new_13401, ___D_reached_13381_new_13401_nnz_count_13449, 0)
                            ___D_reached_13381_new_13401_use_dense_13456 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_13381_new_13401_to_sparse_13461 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_to_sparse_13461, ___D_reached_13381_new_13401_use_dense_13456, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_96e4470ef11a4b5e8f8690def7f7276a(___D_reached_13381_new_13401_stored_13460, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_use_dense_13456, ___D_reached_13381_new_13401_to_sparse_13461)
                            ___D_reached_13381_new_13401_stored_13460 = glam_release!(___D_reached_13381_new_13401_stored_13460, glam_args)
                            if ___D_reached_13381_new_13401_to_sparse_13461[]
                                ___D_reached_13381_new_13401_to_sparse_13461 = glam_release!(___D_reached_13381_new_13401_to_sparse_13461, glam_args)
                                ___D_reached_13381_new_13401_alt_13446 = glam_release!(___D_reached_13381_new_13401_alt_13446, glam_args)
                                ___D_reached_13381_new_13401_alt_13446 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13381_new_13401, 0), ))
                                (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_use_dense_13456, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_fa7fc8a482714c3cbf7ce1f8bb2d819c(__D_reached_13381_new_13401, ___D_reached_13381_new_13401_use_dense_13456, __D_bucket_13361_prev_13391, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_alt_13446, finch_size(__D_reached_13381_new_13401, 0))
                            else
                                ___D_reached_13381_new_13401_to_sparse_13461 = glam_release!(___D_reached_13381_new_13401_to_sparse_13461, glam_args)
                            end
                        else
                            ___D_reached_13381_new_13401_alt_13446 = glam_release!(___D_reached_13381_new_13401_alt_13446, glam_args)
                            ___D_reached_13381_new_13401_alt_13446 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13363, 1), ))
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_use_dense_13456, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_89be04d50d444fc9b38a53f078f66a5f(__active_13392_alt_13436, _G_L_13363, ___D_reached_13381_new_13401_use_dense_13456, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, _G_H_13366, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_alt_13446, finch_size(__active_13392_alt_13436, 0), finch_size(_G_L_13363, 1))
                        end
                        ___D_reached_13381_new_13401_in_dense_13448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_76c6e59babe7438f9105c03bc44ab140(___D_reached_13381_new_13401_use_dense_13456, ___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_in_dense_13448)
                        ___D_reached_13381_new_13401_use_dense_13456 = glam_release!(___D_reached_13381_new_13401_use_dense_13456, glam_args)
                    end
                    if ___D_reached_13381_new_13401_in_dense_13448[]
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_5c6d3cbfc1e540be81af083453af841e(D, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, finch_size(D, 0))
                        ___D_reached_13381_new_13401_stored_13441 = glam_nnz(__D_reached_13381_new_13401, ___D_reached_13381_new_13401_nnz_count_13449, 0)
                        __active_13392_est_13442 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_13392_use_dense_13440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_5331c1ba80004579a358b60f55ed85fb(___D_reached_13381_new_13401_stored_13441, _active_13392, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_est_13442, __active_13392_use_dense_13440)
                        ___D_reached_13381_new_13401_stored_13441 = glam_release!(___D_reached_13381_new_13401_stored_13441, glam_args)
                        __active_13392_est_13442 = glam_release!(__active_13392_est_13442, glam_args)
                        if __active_13392_use_dense_13440[]
                            __active_13392_nnz_count_13439 = glam_release!(__active_13392_nnz_count_13439, glam_args)
                            _active_13392 = glam_release!(_active_13392, glam_args)
                            _active_13392 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13381_new_13401, 0), ))
                            __active_13392_nnz_count_13439 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_nnz_count_13439, ) = kernel_bfbbad8ed5c84afb928176c891d8613e(__D_reached_13381_new_13401, __D_bucket_13361_prev_13391, D, _lo_13379, _hi_13380, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _start_13360, _active_13392, __active_13392_nnz_count_13439, finch_size(__D_reached_13381_new_13401, 0))
                            __active_13392_use_dense_13440 = glam_release!(__active_13392_use_dense_13440, glam_args)
                            __active_13392_stored_13443 = glam_nnz(_active_13392, __active_13392_nnz_count_13439, 0)
                            __active_13392_use_dense_13440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_13392_to_sparse_13444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_to_sparse_13444, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_c7f9dcf6d6f6499fa9280a63f2aea15d(__active_13392_stored_13443, _active_13392, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_use_dense_13440, __active_13392_to_sparse_13444)
                            __active_13392_stored_13443 = glam_release!(__active_13392_stored_13443, glam_args)
                            if __active_13392_to_sparse_13444[]
                                __active_13392_to_sparse_13444 = glam_release!(__active_13392_to_sparse_13444, glam_args)
                                __active_13392_alt_13436 = glam_release!(__active_13392_alt_13436, glam_args)
                                __active_13392_alt_13436 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13392, 0), ))
                                (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_9be45eb5c1734ace9b3a0eb50c61e2a3(_active_13392, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_alt_13436, finch_size(_active_13392, 0))
                            else
                                __active_13392_to_sparse_13444 = glam_release!(__active_13392_to_sparse_13444, glam_args)
                            end
                        else
                            __active_13392_alt_13436 = glam_release!(__active_13392_alt_13436, glam_args)
                            __active_13392_alt_13436 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13381_new_13401, 0), ))
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_62183bb1c4dd4f66a2830d2adef744eb(__D_reached_13381_new_13401, __D_bucket_13361_prev_13391, D, _lo_13379, _hi_13380, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _start_13360, __active_13392_alt_13436, finch_size(__D_reached_13381_new_13401, 0))
                        end
                    else
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_152d8705b03949bf88f7c6a414c5adba(D, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, finch_size(D, 0))
                        ___D_reached_13381_new_13401_stored_13441 = glam_dimension_size(___D_reached_13381_new_13401_alt_13446, 0)
                        __active_13392_est_13442 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_13392_use_dense_13440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_5331c1ba80004579a358b60f55ed85fb(___D_reached_13381_new_13401_stored_13441, _active_13392, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_est_13442, __active_13392_use_dense_13440)
                        ___D_reached_13381_new_13401_stored_13441 = glam_release!(___D_reached_13381_new_13401_stored_13441, glam_args)
                        __active_13392_est_13442 = glam_release!(__active_13392_est_13442, glam_args)
                        if __active_13392_use_dense_13440[]
                            __active_13392_nnz_count_13439 = glam_release!(__active_13392_nnz_count_13439, glam_args)
                            _active_13392 = glam_release!(_active_13392, glam_args)
                            _active_13392 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13381_new_13401_alt_13446, 0), ))
                            __active_13392_nnz_count_13439 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_nnz_count_13439, ) = kernel_48897bacbd3240e7ac96a58df8ea00a6(___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, D, _lo_13379, _hi_13380, ___D_reached_13381_new_13401_in_dense_13448, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _start_13360, _active_13392, __active_13392_nnz_count_13439, finch_size(___D_reached_13381_new_13401_alt_13446, 0))
                            __active_13392_use_dense_13440 = glam_release!(__active_13392_use_dense_13440, glam_args)
                            __active_13392_stored_13443 = glam_nnz(_active_13392, __active_13392_nnz_count_13439, 0)
                            __active_13392_use_dense_13440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_13392_to_sparse_13444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_to_sparse_13444, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_c7f9dcf6d6f6499fa9280a63f2aea15d(__active_13392_stored_13443, _active_13392, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_use_dense_13440, __active_13392_to_sparse_13444)
                            __active_13392_stored_13443 = glam_release!(__active_13392_stored_13443, glam_args)
                            if __active_13392_to_sparse_13444[]
                                __active_13392_to_sparse_13444 = glam_release!(__active_13392_to_sparse_13444, glam_args)
                                __active_13392_alt_13436 = glam_release!(__active_13392_alt_13436, glam_args)
                                __active_13392_alt_13436 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13392, 0), ))
                                (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_9be45eb5c1734ace9b3a0eb50c61e2a3(_active_13392, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_alt_13436, finch_size(_active_13392, 0))
                            else
                                __active_13392_to_sparse_13444 = glam_release!(__active_13392_to_sparse_13444, glam_args)
                            end
                        else
                            __active_13392_alt_13436 = glam_release!(__active_13392_alt_13436, glam_args)
                            __active_13392_alt_13436 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_13381_new_13401_alt_13446, 0), ))
                            (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_08801be04c8b4e2da7e7e32703866333(___D_reached_13381_new_13401_alt_13446, __D_bucket_13361_prev_13391, D, _lo_13379, _hi_13380, ___D_reached_13381_new_13401_in_dense_13448, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _start_13360, __active_13392_alt_13436, finch_size(___D_reached_13381_new_13401_alt_13446, 0))
                        end
                    end
                    __active_13392_in_dense_13438 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_in_dense_13438, __active_13392_use_dense_13440, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_d8f3417781a74a1ca0a0ea3982a9ab4c(__active_13392_use_dense_13440, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_in_dense_13438)
                    if __active_13392_use_dense_13440[]
                        __active_13392_use_dense_13440 = glam_release!(__active_13392_use_dense_13440, glam_args)
                        _changed_13402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_in_dense_13438, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _changed_13402, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_1db156b9ec1a4dc4a75a556b7a4593de(_active_13392, D, _lo_13379, _hi_13380, __D_bucket_13361_prev_13391, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_in_dense_13438, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _start_13360, _changed_13402, finch_size(_active_13392, 0))
                    else
                        __active_13392_use_dense_13440 = glam_release!(__active_13392_use_dense_13440, glam_args)
                        _changed_13402 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_bucket_13361_prev_13391, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_in_dense_13438, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _changed_13402, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_a6665cebdaa541e7b0aa6fcc8baeb2f5(__active_13392_alt_13436, D, _lo_13379, _hi_13380, __D_bucket_13361_prev_13391, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_in_dense_13438, _G_H_13366, _G_L_13363, _active_13392, _bucket_13377, _delta_13359, _start_13360, _changed_13402, finch_size(__active_13392_alt_13436, 0))
                    end
                end
                _changed_13402 = glam_release!(_changed_13402, glam_args)
                __active_13392_in_alt_13445 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, __active_13392_in_alt_13445, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_36778790e82247e68b7095f4129f65c0(__active_13392_in_dense_13438, ___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_dense_13448, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __active_13392_in_alt_13445)
                __D_bucket_13361_prev_13391 = glam_release!(__D_bucket_13361_prev_13391, glam_args)
                __active_13392_in_dense_13438 = glam_release!(__active_13392_in_dense_13438, glam_args)
                __active_13392_nnz_count_13439 = glam_release!(__active_13392_nnz_count_13439, glam_args)
                _active_13392 = glam_release!(_active_13392, glam_args)
                if __active_13392_in_alt_13445[]
                    __active_13392_in_alt_13445 = glam_release!(__active_13392_in_alt_13445, glam_args)
                else
                    __active_13392_in_alt_13445 = glam_release!(__active_13392_in_alt_13445, glam_args)
                end
                ___D_reached_13381_new_13401_in_alt_13462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_13381_new_13401_alt_13446, ___D_reached_13381_new_13401_in_alt_13462, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ) = kernel_dcdf4785ab8c406981d31c134c40c658(___D_reached_13381_new_13401_in_dense_13448, ___D_reached_13381_new_13401_alt_13446, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_in_alt_13462)
                ___D_reached_13381_new_13401_in_dense_13448 = glam_release!(___D_reached_13381_new_13401_in_dense_13448, glam_args)
                if ___D_reached_13381_new_13401_in_alt_13462[]
                    ___D_reached_13381_new_13401_in_alt_13462 = glam_release!(___D_reached_13381_new_13401_in_alt_13462, glam_args)
                    ___D_reached_13381_new_13401_nnz_count_13449 = glam_release!(___D_reached_13381_new_13401_nnz_count_13449, glam_args)
                    __D_reached_13381_new_13401 = glam_release!(__D_reached_13381_new_13401, glam_args)
                    __D_reached_13381_new_13401 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13381_new_13401_alt_13446, 0), ))
                    ___D_reached_13381_new_13401_nnz_count_13449 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_13381_new_13401_alt_13446, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, ___D_reached_13381_new_13401_nnz_count_13449, ) = kernel_3fb58146a7924c67a82f11e321907ccb(___D_reached_13381_new_13401_alt_13446, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _delta_13359, _hi_13380, _lo_13379, _start_13360, D, __D_reached_13381_new_13401, ___D_reached_13381_new_13401_nnz_count_13449, finch_size(___D_reached_13381_new_13401_alt_13446, 0))
                else
                    ___D_reached_13381_new_13401_in_alt_13462 = glam_release!(___D_reached_13381_new_13401_in_alt_13462, glam_args)
                end
                _D_bucket_13361 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_13383 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_13378 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_13385 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_13381_new_13401_alt_13446, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_H_13366, _G_L_13363, _bucket_13377, _condition_13385, _delta_13359, _start_13360, D, ) = kernel_a924b6f2773f46ce85bc60065a2598de(D, _lo_13379, _hi_13380, _G_H_13366, _bucket_13377, _start_13360, _delta_13359, ___D_reached_13381_new_13401_alt_13446, __D_reached_13381_new_13401, __G_L_13363_stored_13452, __G_L_13363_stored_13458, __active_13392_alt_13436, _G_L_13363, _D_bucket_13361, _D_reached_heavy_13383, _remaining_13378, _condition_13385, finch_size(D, 0))
                _D_bucket_13361 = glam_release!(_D_bucket_13361, glam_args)
                _D_reached_heavy_13383 = glam_release!(_D_reached_heavy_13383, glam_args)
                _hi_13380 = glam_release!(_hi_13380, glam_args)
                _lo_13379 = glam_release!(_lo_13379, glam_args)
                _remaining_13378 = glam_release!(_remaining_13378, glam_args)
            end
            _condition_13385 = glam_release!(_condition_13385, glam_args)
            ___D_reached_13381_new_13401_alt_13446 = glam_release!(___D_reached_13381_new_13401_alt_13446, glam_args)
            ___D_reached_13381_new_13401_nnz_count_13449 = glam_release!(___D_reached_13381_new_13401_nnz_count_13449, glam_args)
            __D_reached_13381_new_13401 = glam_release!(__D_reached_13381_new_13401, glam_args)
            __G_L_13363_stored_13452 = glam_release!(__G_L_13363_stored_13452, glam_args)
            __G_L_13363_stored_13458 = glam_release!(__G_L_13363_stored_13458, glam_args)
            __active_13392_alt_13436 = glam_release!(__active_13392_alt_13436, glam_args)
            _G_H_13366 = glam_release!(_G_H_13366, glam_args)
            _G_L_13363 = glam_release!(_G_L_13363, glam_args)
            _bucket_13377 = glam_release!(_bucket_13377, glam_args)
            _delta_13359 = glam_release!(_delta_13359, glam_args)
            _start_13360 = glam_release!(_start_13360, glam_args)
        end
    else
        _condition_13388 = glam_release!(_condition_13388, glam_args)
        _active_13396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _D_prev_13395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _init_arg_13408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        __active_13396_nnz_count_13466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_13395, _active_13396, _init_arg_13408, D, G, __active_13396_nnz_count_13466, ) = kernel_2b0497b71f004c67abe840d31ac15bbf(D, D_new, G, _active_13396, _D_prev_13395, _init_arg_13408, __active_13396_nnz_count_13466, finch_size(D, 0))
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_13405 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13408[]))), Int(_init_arg_13408[])))
        _init_arg_13408 = glam_release!(_init_arg_13408, glam_args)
        __D_new_new_13405_nnz_count_13477 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_13406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_13464 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_new_new_13405, _D_prev_13395, _active_13396, _changed_13406, _init_arg_13464, D, G, ) = kernel_d3665321fbef4c24b77d106e9a7bcbf0(_active_13396, _D_new_new_13405, _D_prev_13395, D, G, _changed_13406, _init_arg_13464)
        __active_13396_alt_13463 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13464[]))), Int(_init_arg_13464[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13464[])), Finch.PlusOneVector(Int64[])))
        _init_arg_13464 = glam_release!(_init_arg_13464, glam_args)
        __active_13396_in_dense_13465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _init_arg_13475 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_13396_alt_13463, __active_13396_in_dense_13465, _D_new_new_13405, _D_prev_13395, _active_13396, _changed_13406, _init_arg_13475, D, G, ) = kernel_3d5e73207f524789b9a811d00f233ffb(_D_new_new_13405, __active_13396_alt_13463, _D_prev_13395, _active_13396, _changed_13406, D, G, __active_13396_in_dense_13465, _init_arg_13475)
        __D_new_new_13405_alt_13474 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13475[]))), Int(_init_arg_13475[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13475[])), Finch.PlusOneVector(Int64[])))
        _init_arg_13475 = glam_release!(_init_arg_13475, glam_args)
        __D_new_new_13405_in_dense_13476 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_in_dense_13465, _D_new_new_13405, _D_prev_13395, _active_13396, _changed_13406, D, G, ) = kernel_3a338ee2adca4add8222e8e115d391b9(__D_new_new_13405_alt_13474, __active_13396_alt_13463, __active_13396_in_dense_13465, _D_new_new_13405, _D_prev_13395, _active_13396, _changed_13406, D, G, __D_new_new_13405_in_dense_13476)
        _G_stored_13480 = glam_dimension_size(G, 1)
        _G_stored_13486 = glam_dimension_size(G, 1)
        while _changed_13406[]
            _changed_13406 = glam_release!(_changed_13406, glam_args)
            __D_new_new_13405_in_dense_13476 = glam_release!(__D_new_new_13405_in_dense_13476, glam_args)
            if __active_13396_in_dense_13465[]
                __active_13396_in_dense_13465 = glam_release!(__active_13396_in_dense_13465, glam_args)
                __active_13396_stored_13479 = glam_nnz(_active_13396, __active_13396_nnz_count_13466, 0)
                __D_new_new_13405_est_13481 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_13405_use_dense_13478 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_13405_alt_13474, __D_new_new_13405_use_dense_13478, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_0417979703f4470aa9f7a8df99584776(__active_13396_stored_13479, G, _G_stored_13480, _D_new_new_13405, __D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_prev_13395, _G_stored_13486, _active_13396, D, __D_new_new_13405_est_13481, __D_new_new_13405_use_dense_13478)
                __D_new_new_13405_est_13481 = glam_release!(__D_new_new_13405_est_13481, glam_args)
                __active_13396_stored_13479 = glam_release!(__active_13396_stored_13479, glam_args)
                if __D_new_new_13405_use_dense_13478[]
                    __D_new_new_13405_nnz_count_13477 = glam_release!(__D_new_new_13405_nnz_count_13477, glam_args)
                    _D_new_new_13405 = glam_release!(_D_new_new_13405, glam_args)
                    _D_new_new_13405 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_13405_nnz_count_13477 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __D_new_new_13405_nnz_count_13477, ) = kernel_9559138c9fd64addb98aef30e673e5d0(_active_13396, G, __D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_prev_13395, _G_stored_13480, _G_stored_13486, D, _D_new_new_13405, __D_new_new_13405_nnz_count_13477, finch_size(_active_13396, 0), finch_size(G, 1))
                    __D_new_new_13405_use_dense_13478 = glam_release!(__D_new_new_13405_use_dense_13478, glam_args)
                    __D_new_new_13405_stored_13482 = glam_nnz(_D_new_new_13405, __D_new_new_13405_nnz_count_13477, 0)
                    __D_new_new_13405_use_dense_13478 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_13405_to_sparse_13483 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_to_sparse_13483, __D_new_new_13405_use_dense_13478, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_50c8b994ca934efdae25f8dfb7316ae7(__D_new_new_13405_stored_13482, _D_new_new_13405, __D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __D_new_new_13405_use_dense_13478, __D_new_new_13405_to_sparse_13483)
                    __D_new_new_13405_stored_13482 = glam_release!(__D_new_new_13405_stored_13482, glam_args)
                    if __D_new_new_13405_to_sparse_13483[]
                        __D_new_new_13405_to_sparse_13483 = glam_release!(__D_new_new_13405_to_sparse_13483, glam_args)
                        __D_new_new_13405_alt_13474 = glam_release!(__D_new_new_13405_alt_13474, glam_args)
                        __D_new_new_13405_alt_13474 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13405, 0), ))
                        (__D_new_new_13405_alt_13474, __D_new_new_13405_use_dense_13478, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_65ce8d4e539740ee9c37e1ec056675df(_D_new_new_13405, __D_new_new_13405_use_dense_13478, __active_13396_alt_13463, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __D_new_new_13405_alt_13474, finch_size(_D_new_new_13405, 0))
                    else
                        __D_new_new_13405_to_sparse_13483 = glam_release!(__D_new_new_13405_to_sparse_13483, glam_args)
                    end
                else
                    __D_new_new_13405_alt_13474 = glam_release!(__D_new_new_13405_alt_13474, glam_args)
                    __D_new_new_13405_alt_13474 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_use_dense_13478, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_5af273feecc4425eac478ed46d07db97(_active_13396, G, __D_new_new_13405_use_dense_13478, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, D, __D_new_new_13405_alt_13474, finch_size(_active_13396, 0), finch_size(G, 1))
                end
                __D_new_new_13405_in_dense_13476 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_f3b4ad4eb052424f91429d6db9621e13(__D_new_new_13405_use_dense_13478, __D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __D_new_new_13405_in_dense_13476)
                __D_new_new_13405_use_dense_13478 = glam_release!(__D_new_new_13405_use_dense_13478, glam_args)
            else
                __active_13396_in_dense_13465 = glam_release!(__active_13396_in_dense_13465, glam_args)
                ___active_13396_alt_13463_stored_13485 = glam_dimension_size(__active_13396_alt_13463, 0)
                __D_new_new_13405_est_13487 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_13405_use_dense_13484 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_13405_alt_13474, __D_new_new_13405_use_dense_13484, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_6f8a93a6f30d4871b261209ee9f388e6(___active_13396_alt_13463_stored_13485, G, _G_stored_13486, _D_new_new_13405, __D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_prev_13395, _G_stored_13480, _active_13396, D, __D_new_new_13405_est_13487, __D_new_new_13405_use_dense_13484)
                ___active_13396_alt_13463_stored_13485 = glam_release!(___active_13396_alt_13463_stored_13485, glam_args)
                __D_new_new_13405_est_13487 = glam_release!(__D_new_new_13405_est_13487, glam_args)
                if __D_new_new_13405_use_dense_13484[]
                    __D_new_new_13405_nnz_count_13477 = glam_release!(__D_new_new_13405_nnz_count_13477, glam_args)
                    _D_new_new_13405 = glam_release!(_D_new_new_13405, glam_args)
                    _D_new_new_13405 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_13405_nnz_count_13477 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __D_new_new_13405_nnz_count_13477, ) = kernel_6071185391b9424eb315b6171400f1ee(__active_13396_alt_13463, G, __D_new_new_13405_alt_13474, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, _D_new_new_13405, __D_new_new_13405_nnz_count_13477, finch_size(__active_13396_alt_13463, 0), finch_size(G, 1))
                    __D_new_new_13405_use_dense_13484 = glam_release!(__D_new_new_13405_use_dense_13484, glam_args)
                    __D_new_new_13405_stored_13488 = glam_nnz(_D_new_new_13405, __D_new_new_13405_nnz_count_13477, 0)
                    __D_new_new_13405_use_dense_13484 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_13405_to_sparse_13489 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_to_sparse_13489, __D_new_new_13405_use_dense_13484, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_50c8b994ca934efdae25f8dfb7316ae7(__D_new_new_13405_stored_13488, _D_new_new_13405, __D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __D_new_new_13405_use_dense_13484, __D_new_new_13405_to_sparse_13489)
                    __D_new_new_13405_stored_13488 = glam_release!(__D_new_new_13405_stored_13488, glam_args)
                    if __D_new_new_13405_to_sparse_13489[]
                        __D_new_new_13405_to_sparse_13489 = glam_release!(__D_new_new_13405_to_sparse_13489, glam_args)
                        __D_new_new_13405_alt_13474 = glam_release!(__D_new_new_13405_alt_13474, glam_args)
                        __D_new_new_13405_alt_13474 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13405, 0), ))
                        (__D_new_new_13405_alt_13474, __D_new_new_13405_use_dense_13484, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_65ce8d4e539740ee9c37e1ec056675df(_D_new_new_13405, __D_new_new_13405_use_dense_13484, __active_13396_alt_13463, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __D_new_new_13405_alt_13474, finch_size(_D_new_new_13405, 0))
                    else
                        __D_new_new_13405_to_sparse_13489 = glam_release!(__D_new_new_13405_to_sparse_13489, glam_args)
                    end
                else
                    __D_new_new_13405_alt_13474 = glam_release!(__D_new_new_13405_alt_13474, glam_args)
                    __D_new_new_13405_alt_13474 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_use_dense_13484, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_171ab9ff402f4f1fb7079338df3a0d27(__active_13396_alt_13463, G, __D_new_new_13405_use_dense_13484, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, __D_new_new_13405_alt_13474, finch_size(__active_13396_alt_13463, 0), finch_size(G, 1))
                end
                __D_new_new_13405_in_dense_13476 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_f3b4ad4eb052424f91429d6db9621e13(__D_new_new_13405_use_dense_13484, __D_new_new_13405_alt_13474, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __D_new_new_13405_in_dense_13476)
                __D_new_new_13405_use_dense_13484 = glam_release!(__D_new_new_13405_use_dense_13484, glam_args)
            end
            if __D_new_new_13405_in_dense_13476[]
                (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_3cac17c69ee34d5b939bf9d34eb5e493(D, _D_new_new_13405, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, G, finch_size(D, 0))
                _D_stored_13468 = glam_dimension_size(D, 0)
                __D_new_new_13405_stored_13469 = glam_nnz(_D_new_new_13405, __D_new_new_13405_nnz_count_13477, 0)
                __active_13396_est_13470 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_13396_use_dense_13467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_ec2954809707413cabffa8df3e14cf46(_D_stored_13468, __D_new_new_13405_stored_13469, _active_13396, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, D, G, __active_13396_est_13470, __active_13396_use_dense_13467)
                __D_new_new_13405_stored_13469 = glam_release!(__D_new_new_13405_stored_13469, glam_args)
                __active_13396_est_13470 = glam_release!(__active_13396_est_13470, glam_args)
                _D_stored_13468 = glam_release!(_D_stored_13468, glam_args)
                if __active_13396_use_dense_13467[]
                    __active_13396_nnz_count_13466 = glam_release!(__active_13396_nnz_count_13466, glam_args)
                    _active_13396 = glam_release!(_active_13396, glam_args)
                    _active_13396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_new_new_13405, 0), ))
                    __active_13396_nnz_count_13466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __active_13396_nnz_count_13466, ) = kernel_1e6f617bbd38401ca23412a9e54a2274(_D_new_new_13405, _D_prev_13395, D, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _G_stored_13480, _G_stored_13486, G, _active_13396, __active_13396_nnz_count_13466, finch_size(_D_new_new_13405, 0))
                    __active_13396_use_dense_13467 = glam_release!(__active_13396_use_dense_13467, glam_args)
                    __active_13396_stored_13471 = glam_nnz(_active_13396, __active_13396_nnz_count_13466, 0)
                    __active_13396_use_dense_13467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_13396_to_sparse_13472 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_to_sparse_13472, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_5330e131ad244dd2b861113aa37770ed(__active_13396_stored_13471, _active_13396, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, D, G, __active_13396_use_dense_13467, __active_13396_to_sparse_13472)
                    __active_13396_stored_13471 = glam_release!(__active_13396_stored_13471, glam_args)
                    if __active_13396_to_sparse_13472[]
                        __active_13396_to_sparse_13472 = glam_release!(__active_13396_to_sparse_13472, glam_args)
                        __active_13396_alt_13463 = glam_release!(__active_13396_alt_13463, glam_args)
                        __active_13396_alt_13463 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13396, 0), ))
                        (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_542695b1240c4f38b5b7b93e2ec342b6(_active_13396, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, D, G, __active_13396_alt_13463, finch_size(_active_13396, 0))
                    else
                        __active_13396_to_sparse_13472 = glam_release!(__active_13396_to_sparse_13472, glam_args)
                    end
                else
                    __active_13396_alt_13463 = glam_release!(__active_13396_alt_13463, glam_args)
                    __active_13396_alt_13463 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13405, 0), ))
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_105df5bfe0ea49d9aa3ba05879637c67(_D_new_new_13405, _D_prev_13395, D, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_use_dense_13467, _G_stored_13480, _G_stored_13486, _active_13396, G, __active_13396_alt_13463, finch_size(_D_new_new_13405, 0))
                end
            else
                (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_2932497ff4eb48d0ba0bd2521fa815e5(D, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, G, finch_size(D, 0))
                _D_stored_13468 = glam_dimension_size(D, 0)
                __D_new_new_13405_stored_13469 = glam_dimension_size(__D_new_new_13405_alt_13474, 0)
                __active_13396_est_13470 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_13396_use_dense_13467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_ec2954809707413cabffa8df3e14cf46(_D_stored_13468, __D_new_new_13405_stored_13469, _active_13396, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, D, G, __active_13396_est_13470, __active_13396_use_dense_13467)
                __D_new_new_13405_stored_13469 = glam_release!(__D_new_new_13405_stored_13469, glam_args)
                __active_13396_est_13470 = glam_release!(__active_13396_est_13470, glam_args)
                _D_stored_13468 = glam_release!(_D_stored_13468, glam_args)
                if __active_13396_use_dense_13467[]
                    __active_13396_nnz_count_13466 = glam_release!(__active_13396_nnz_count_13466, glam_args)
                    _active_13396 = glam_release!(_active_13396, glam_args)
                    _active_13396 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_new_new_13405_alt_13474, 0), ))
                    __active_13396_nnz_count_13466 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __active_13396_nnz_count_13466, ) = kernel_64acc6da4ba34569b4c421171b438109(__D_new_new_13405_alt_13474, _D_prev_13395, D, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _G_stored_13480, _G_stored_13486, G, _active_13396, __active_13396_nnz_count_13466, finch_size(__D_new_new_13405_alt_13474, 0))
                    __active_13396_use_dense_13467 = glam_release!(__active_13396_use_dense_13467, glam_args)
                    __active_13396_stored_13471 = glam_nnz(_active_13396, __active_13396_nnz_count_13466, 0)
                    __active_13396_use_dense_13467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_13396_to_sparse_13472 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_to_sparse_13472, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_5330e131ad244dd2b861113aa37770ed(__active_13396_stored_13471, _active_13396, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, D, G, __active_13396_use_dense_13467, __active_13396_to_sparse_13472)
                    __active_13396_stored_13471 = glam_release!(__active_13396_stored_13471, glam_args)
                    if __active_13396_to_sparse_13472[]
                        __active_13396_to_sparse_13472 = glam_release!(__active_13396_to_sparse_13472, glam_args)
                        __active_13396_alt_13463 = glam_release!(__active_13396_alt_13463, glam_args)
                        __active_13396_alt_13463 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13396, 0), ))
                        (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_542695b1240c4f38b5b7b93e2ec342b6(_active_13396, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, D, G, __active_13396_alt_13463, finch_size(_active_13396, 0))
                    else
                        __active_13396_to_sparse_13472 = glam_release!(__active_13396_to_sparse_13472, glam_args)
                    end
                else
                    __active_13396_alt_13463 = glam_release!(__active_13396_alt_13463, glam_args)
                    __active_13396_alt_13463 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_13405_alt_13474, 0), ))
                    (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_fd1999bef9444c7e85324d687ebab0b3(__D_new_new_13405_alt_13474, _D_prev_13395, D, __D_new_new_13405_in_dense_13476, __active_13396_use_dense_13467, _D_new_new_13405, _G_stored_13480, _G_stored_13486, _active_13396, G, __active_13396_alt_13463, finch_size(__D_new_new_13405_alt_13474, 0))
                end
            end
            __active_13396_in_dense_13465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_in_dense_13465, __active_13396_use_dense_13467, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, ) = kernel_7f03e39d03484dcf9f502d9e1f35f594(__active_13396_use_dense_13467, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, D, G, __active_13396_in_dense_13465)
            if __active_13396_use_dense_13467[]
                __active_13396_use_dense_13467 = glam_release!(__active_13396_use_dense_13467, glam_args)
                _changed_13406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_in_dense_13465, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, _changed_13406, D, G, ) = kernel_0db6247dc3b34f829a22a4312f409590(_active_13396, D, _D_prev_13395, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_in_dense_13465, _D_new_new_13405, _G_stored_13480, _G_stored_13486, G, _changed_13406, finch_size(_active_13396, 0))
            else
                __active_13396_use_dense_13467 = glam_release!(__active_13396_use_dense_13467, glam_args)
                _changed_13406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_alt_13463, __active_13396_in_dense_13465, _D_new_new_13405, _D_prev_13395, _G_stored_13480, _G_stored_13486, _active_13396, _changed_13406, D, G, ) = kernel_7d79172e6b8644a3a9f5195abc9dc857(__active_13396_alt_13463, D, _D_prev_13395, __D_new_new_13405_alt_13474, __D_new_new_13405_in_dense_13476, __active_13396_in_dense_13465, _D_new_new_13405, _G_stored_13480, _G_stored_13486, _active_13396, G, _changed_13406, finch_size(__active_13396_alt_13463, 0))
            end
        end
        _changed_13406 = glam_release!(_changed_13406, glam_args)
        __active_13396_in_alt_13473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_13405_in_dense_13476, __active_13396_in_alt_13473, D, ) = kernel_4ccd38756c524564b22f501447ffc16d(__active_13396_in_dense_13465, __D_new_new_13405_in_dense_13476, D, __active_13396_in_alt_13473)
        __D_new_new_13405_alt_13474 = glam_release!(__D_new_new_13405_alt_13474, glam_args)
        __D_new_new_13405_nnz_count_13477 = glam_release!(__D_new_new_13405_nnz_count_13477, glam_args)
        __active_13396_alt_13463 = glam_release!(__active_13396_alt_13463, glam_args)
        __active_13396_in_dense_13465 = glam_release!(__active_13396_in_dense_13465, glam_args)
        __active_13396_nnz_count_13466 = glam_release!(__active_13396_nnz_count_13466, glam_args)
        _D_new_new_13405 = glam_release!(_D_new_new_13405, glam_args)
        _D_prev_13395 = glam_release!(_D_prev_13395, glam_args)
        _G_stored_13480 = glam_release!(_G_stored_13480, glam_args)
        _G_stored_13486 = glam_release!(_G_stored_13486, glam_args)
        _active_13396 = glam_release!(_active_13396, glam_args)
        if __active_13396_in_alt_13473[]
            __active_13396_in_alt_13473 = glam_release!(__active_13396_in_alt_13473, glam_args)
        else
            __active_13396_in_alt_13473 = glam_release!(__active_13396_in_alt_13473, glam_args)
        end
        __D_new_new_13405_in_alt_13490 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_13405_in_alt_13490, D, ) = kernel_a4254dfeb65842b0a61345cb679be8c5(__D_new_new_13405_in_dense_13476, D, __D_new_new_13405_in_alt_13490)
        __D_new_new_13405_in_dense_13476 = glam_release!(__D_new_new_13405_in_dense_13476, glam_args)
        if __D_new_new_13405_in_alt_13490[]
            __D_new_new_13405_in_alt_13490 = glam_release!(__D_new_new_13405_in_alt_13490, glam_args)
        else
            __D_new_new_13405_in_alt_13490 = glam_release!(__D_new_new_13405_in_alt_13490, glam_args)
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
