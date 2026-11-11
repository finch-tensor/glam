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
    Finch.@finch_kernel function kernel_c23ba2bfe6034b958f19cbab15719ec9_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_c23ba2bfe6034b958f19cbab15719ec9(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_c23ba2bfe6034b958f19cbab15719ec9_scalars(v0, v1, glam_s_v2, glam_s_v3)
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
    Finch.@finch_kernel function kernel_2003cc8df8c3491b8ad039b3aab6deeb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

function kernel_2003cc8df8c3491b8ad039b3aab6deeb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_2003cc8df8c3491b8ad039b3aab6deeb_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9)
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
    Finch.@finch_kernel function kernel_c266608452ae47a3a9749f9102d6f158_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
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

function kernel_c266608452ae47a3a9749f9102d6f158(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_c266608452ae47a3a9749f9102d6f158_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7)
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
    Finch.@finch_kernel function kernel_19244d8fc709422c895ad41c127b578c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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

function kernel_19244d8fc709422c895ad41c127b578c(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{true, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_19244d8fc709422c895ad41c127b578c_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8)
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
    Finch.@finch_kernel function kernel_64487aa9e65f49da84729c1fdca2303f_scalars(v0,v1,v2,v3,v4,v5,v6)
        v5[] := finch_size(v0,0)
        v6[] := finch_size(v0,1)
        return v1,v2,v5,v6,v3,v0,v4
    end
end)

function kernel_64487aa9e65f49da84729c1fdca2303f(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_64487aa9e65f49da84729c1fdca2303f_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6)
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
    Finch.@finch_kernel function kernel_56964b049776433a86c50e4fdf6188a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v6,v8,v2,v9,v10,v3,v4,v5
    end
end)

function kernel_56964b049776433a86c50e4fdf6188a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_56964b049776433a86c50e4fdf6188a5_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10)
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
    Finch.@finch_kernel function kernel_1f801b3254fd476aa85a2a5c15c6db88_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_1f801b3254fd476aa85a2a5c15c6db88(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_1f801b3254fd476aa85a2a5c15c6db88_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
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
    Finch.@finch_kernel function kernel_b098219f0ec845bf9d18a1d0dae555d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_b098219f0ec845bf9d18a1d0dae555d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_b098219f0ec845bf9d18a1d0dae555d6_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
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
    Finch.@finch_kernel function kernel_f6d7a739d790496db9fd9dc2db5fccbc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v0,v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_f6d7a739d790496db9fd9dc2db5fccbc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_f6d7a739d790496db9fd9dc2db5fccbc_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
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
    Finch.@finch_kernel function kernel_be8592acecfe4c01bd073df071b9034e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_be8592acecfe4c01bd073df071b9034e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_be8592acecfe4c01bd073df071b9034e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
    Finch.@finch_kernel function kernel_0ad403284ca24c13bea082e9e1017014_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v17[] := (v16[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v17,v6,v4,v7,v3,v8,v9,v10,v11,v12,v13,v14,v15,v2
    end
end)

function kernel_0ad403284ca24c13bea082e9e1017014(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_0ad403284ca24c13bea082e9e1017014_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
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
    Finch.@finch_kernel function kernel_54a9e08c71724e4db368f61034e6b648_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_54a9e08c71724e4db368f61034e6b648(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_54a9e08c71724e4db368f61034e6b648_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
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
    Finch.@finch_kernel function kernel_393885e3ad6e43818c22d2afdd624987_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v3,v17,v16,v4,v2,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_393885e3ad6e43818c22d2afdd624987(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_393885e3ad6e43818c22d2afdd624987_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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
    Finch.@finch_kernel function kernel_8ba2eb404e194f5782dd2763cf6a8063_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_8ba2eb404e194f5782dd2763cf6a8063(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_8ba2eb404e194f5782dd2763cf6a8063_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, v16)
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
    Finch.@finch_kernel function kernel_6f100067911042be9dfbb97cb346fc54_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_6f100067911042be9dfbb97cb346fc54(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_6f100067911042be9dfbb97cb346fc54_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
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
    Finch.@finch_kernel function kernel_0e2cae3ee4b04de8a6c191306dfb5ab1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_0e2cae3ee4b04de8a6c191306dfb5ab1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_0e2cae3ee4b04de8a6c191306dfb5ab1_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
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
    Finch.@finch_kernel function kernel_562e795f2a4447e8a50aec5d09788b76_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v16[] := (v15[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v16,v6,v4,v0,v7,v3,v8,v9,v10,v11,v12,v13,v14,v2
    end
end)

function kernel_562e795f2a4447e8a50aec5d09788b76(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_562e795f2a4447e8a50aec5d09788b76_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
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
    Finch.@finch_kernel function kernel_46df16161e1f4d688bc1176a15ccb61e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_46df16161e1f4d688bc1176a15ccb61e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_46df16161e1f4d688bc1176a15ccb61e_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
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
# reuses kernel_393885e3ad6e43818c22d2afdd624987

# block kernel 19
# arguments: ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_use_dense#19419 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_use_dense#19419, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
# reuses kernel_8ba2eb404e194f5782dd2763cf6a8063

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
    Finch.@finch_kernel function kernel_76d05a635e924aa5994220640df7bc27_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_76d05a635e924aa5994220640df7bc27(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_76d05a635e924aa5994220640df7bc27_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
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
# reuses kernel_0e2cae3ee4b04de8a6c191306dfb5ab1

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
    Finch.@finch_kernel function kernel_0b1cad04301548c28e883bd64f1483f2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_0b1cad04301548c28e883bd64f1483f2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_0b1cad04301548c28e883bd64f1483f2_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
    Finch.@finch_kernel function kernel_31258dd10f9d4b5f87b2278b0e46daaf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v18,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_31258dd10f9d4b5f87b2278b0e46daaf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_31258dd10f9d4b5f87b2278b0e46daaf_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
    Finch.@finch_kernel function kernel_e1eba831b1204413ab2208971da1e295_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_e1eba831b1204413ab2208971da1e295(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_e1eba831b1204413ab2208971da1e295_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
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
    Finch.@finch_kernel function kernel_799e674a0b844047b6c9dad9b89d4cf6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v3,v4,v5,v6,v7,v18,v17,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_799e674a0b844047b6c9dad9b89d4cf6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_799e674a0b844047b6c9dad9b89d4cf6_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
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
    Finch.@finch_kernel function kernel_f7a349863ab144a6a43721871e7bd549_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_f7a349863ab144a6a43721871e7bd549(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_f7a349863ab144a6a43721871e7bd549_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17)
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
    Finch.@finch_kernel function kernel_5a76bb5d843746c08bdd843fbe7b2fa6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_5a76bb5d843746c08bdd843fbe7b2fa6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_5a76bb5d843746c08bdd843fbe7b2fa6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
    Finch.@finch_kernel function kernel_94f3b600da1244b283eb94d8b21963d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_94f3b600da1244b283eb94d8b21963d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_94f3b600da1244b283eb94d8b21963d7_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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
# reuses kernel_31258dd10f9d4b5f87b2278b0e46daaf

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
    Finch.@finch_kernel function kernel_24186b8fea874a76b99dd424b7740a7b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_24186b8fea874a76b99dd424b7740a7b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_24186b8fea874a76b99dd424b7740a7b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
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
# reuses kernel_799e674a0b844047b6c9dad9b89d4cf6

# block kernel 32
# arguments: #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
# reuses kernel_f7a349863ab144a6a43721871e7bd549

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
    Finch.@finch_kernel function kernel_bc541edb8f83460aa8f2a27c44f0eeec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_bc541edb8f83460aa8f2a27c44f0eeec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_bc541edb8f83460aa8f2a27c44f0eeec_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
    Finch.@finch_kernel function kernel_890e66af4a4b4b858b18c0bd1f3d5173_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_890e66af4a4b4b858b18c0bd1f3d5173(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_890e66af4a4b4b858b18c0bd1f3d5173_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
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
    Finch.@finch_kernel function kernel_73109b460a764e1fa19b98b64f0cc3a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_73109b460a764e1fa19b98b64f0cc3a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_73109b460a764e1fa19b98b64f0cc3a9_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
    Finch.@finch_kernel function kernel_aca5af421c164304b88186ed968d3f01_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_aca5af421c164304b88186ed968d3f01(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_aca5af421c164304b88186ed968d3f01_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
    Finch.@finch_kernel function kernel_9c26a942ae954fe5b79f1c7c0bc13fb6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_9c26a942ae954fe5b79f1c7c0bc13fb6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_9c26a942ae954fe5b79f1c7c0bc13fb6_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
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
    Finch.@finch_kernel function kernel_5c2de06d72f74f30b7f5532e0d1265ec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_5c2de06d72f74f30b7f5532e0d1265ec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_5c2de06d72f74f30b7f5532e0d1265ec_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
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
    Finch.@finch_kernel function kernel_f638976726ce45bda096459ee3159697_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_f638976726ce45bda096459ee3159697(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_f638976726ce45bda096459ee3159697_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12)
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
    Finch.@finch_kernel function kernel_56ae87f8c6d2480abb534b63bb24a450_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_56ae87f8c6d2480abb534b63bb24a450(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_56ae87f8c6d2480abb534b63bb24a450_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13)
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
    Finch.@finch_kernel function kernel_620c765f0e834a96b51ca2aa1caa4130_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_620c765f0e834a96b51ca2aa1caa4130(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_620c765f0e834a96b51ca2aa1caa4130_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10)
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
    Finch.@finch_kernel function kernel_5dcf68126d414a22b0b1c56f7f111c8d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v7,v9,v4,v10,v11,v5,v6
    end
end)

function kernel_5dcf68126d414a22b0b1c56f7f111c8d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_5dcf68126d414a22b0b1c56f7f111c8d_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11)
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
    Finch.@finch_kernel function kernel_b73ff985849048489ed324c2d41efbb4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_b73ff985849048489ed324c2d41efbb4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_b73ff985849048489ed324c2d41efbb4_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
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
    Finch.@finch_kernel function kernel_bea4c87455a3426d89680bc63aea60ca_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_bea4c87455a3426d89680bc63aea60ca(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_bea4c87455a3426d89680bc63aea60ca_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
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
    Finch.@finch_kernel function kernel_43f70fd9bfff4fae9976239b51a4b8a6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v0,v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_43f70fd9bfff4fae9976239b51a4b8a6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_43f70fd9bfff4fae9976239b51a4b8a6_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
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
    Finch.@finch_kernel function kernel_13378306b7284a949fd18509b1f3fe3f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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

function kernel_13378306b7284a949fd18509b1f3fe3f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_13378306b7284a949fd18509b1f3fe3f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20)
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
    Finch.@finch_kernel function kernel_dca58d017895481da3e71a2e28a3befe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v18,v6,v4,v3,v7,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_dca58d017895481da3e71a2e28a3befe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_dca58d017895481da3e71a2e28a3befe_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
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
    Finch.@finch_kernel function kernel_7c936eae993f42f09461582a884c1e27_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_7c936eae993f42f09461582a884c1e27(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_7c936eae993f42f09461582a884c1e27_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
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
    Finch.@finch_kernel function kernel_15825a042d304a2a86f09f9ee62f0f60_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v3,v18,v17,v4,v2,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_15825a042d304a2a86f09f9ee62f0f60(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_15825a042d304a2a86f09f9ee62f0f60_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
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
    Finch.@finch_kernel function kernel_cb73a9dace2f41baaec4d1f9832e6fd0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_cb73a9dace2f41baaec4d1f9832e6fd0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_cb73a9dace2f41baaec4d1f9832e6fd0_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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
    Finch.@finch_kernel function kernel_04c47745111f42aca63092aa5a4c4514_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_04c47745111f42aca63092aa5a4c4514(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_04c47745111f42aca63092aa5a4c4514_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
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
    Finch.@finch_kernel function kernel_7d362cd8e6fb488395b71ab62c457665_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_7d362cd8e6fb488395b71ab62c457665(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_7d362cd8e6fb488395b71ab62c457665_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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
    Finch.@finch_kernel function kernel_0d6150c3820a4fcda156917b36c4c9c3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v17[] := (v16[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v17,v6,v4,v7,v3,v0,v8,v2,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_0d6150c3820a4fcda156917b36c4c9c3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_0d6150c3820a4fcda156917b36c4c9c3_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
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
    Finch.@finch_kernel function kernel_de18a75b44964b01ae59465221cb4c2a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_de18a75b44964b01ae59465221cb4c2a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_de18a75b44964b01ae59465221cb4c2a_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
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
# reuses kernel_15825a042d304a2a86f09f9ee62f0f60

# block kernel 56
# arguments: ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_use_dense#19453 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_use_dense#19453, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
# reuses kernel_cb73a9dace2f41baaec4d1f9832e6fd0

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
    Finch.@finch_kernel function kernel_0c75dba3df6a419da35369ff438073be_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_0c75dba3df6a419da35369ff438073be(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_0c75dba3df6a419da35369ff438073be_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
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
# reuses kernel_7d362cd8e6fb488395b71ab62c457665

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
    Finch.@finch_kernel function kernel_0fe9dc015bc243c6847d1e5c3b110bf8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_0fe9dc015bc243c6847d1e5c3b110bf8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_0fe9dc015bc243c6847d1e5c3b110bf8_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
    Finch.@finch_kernel function kernel_fe015e2524564d8486b7546cd6ead8d5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v19[] := (v18[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v2,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_fe015e2524564d8486b7546cd6ead8d5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_fe015e2524564d8486b7546cd6ead8d5_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
    Finch.@finch_kernel function kernel_cee70f4d9c5e444790cca6e1c41b8fa9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_cee70f4d9c5e444790cca6e1c41b8fa9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_cee70f4d9c5e444790cca6e1c41b8fa9_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
    Finch.@finch_kernel function kernel_116cc4dc10324b258ddbb7a2b71d57fd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v3,v4,v5,v6,v7,v8,v9,v19,v18,v10,v11,v2,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_116cc4dc10324b258ddbb7a2b71d57fd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_116cc4dc10324b258ddbb7a2b71d57fd_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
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
    Finch.@finch_kernel function kernel_88de32ea5d2a4b9f8fa88bc2fea1c7a7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_88de32ea5d2a4b9f8fa88bc2fea1c7a7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_88de32ea5d2a4b9f8fa88bc2fea1c7a7_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18)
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
    Finch.@finch_kernel function kernel_2c771d012e3e41d4b59a723eead84ada_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_2c771d012e3e41d4b59a723eead84ada(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_2c771d012e3e41d4b59a723eead84ada_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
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
    Finch.@finch_kernel function kernel_bd9bbda38cce4287b179ee6f9ac9aaba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_bd9bbda38cce4287b179ee6f9ac9aaba(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_bd9bbda38cce4287b179ee6f9ac9aaba_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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
# reuses kernel_fe015e2524564d8486b7546cd6ead8d5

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
    Finch.@finch_kernel function kernel_b5be7b4a5adf4d85a8c7041333938e86_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_b5be7b4a5adf4d85a8c7041333938e86(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_b5be7b4a5adf4d85a8c7041333938e86_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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
# reuses kernel_116cc4dc10324b258ddbb7a2b71d57fd

# block kernel 69
# arguments: #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
# reuses kernel_88de32ea5d2a4b9f8fa88bc2fea1c7a7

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
    Finch.@finch_kernel function kernel_a352260b96b142f798d5004d20a49d5e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_a352260b96b142f798d5004d20a49d5e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_a352260b96b142f798d5004d20a49d5e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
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
    Finch.@finch_kernel function kernel_43164d6e24d2417eb04d8a509557194b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_43164d6e24d2417eb04d8a509557194b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_43164d6e24d2417eb04d8a509557194b_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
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
    Finch.@finch_kernel function kernel_0cb98c26d26b4efbb89f240254bbf1c7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_0cb98c26d26b4efbb89f240254bbf1c7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_0cb98c26d26b4efbb89f240254bbf1c7_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
    Finch.@finch_kernel function kernel_b1c6a67dc17145e2a9c6addd8fe70dec_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_b1c6a67dc17145e2a9c6addd8fe70dec(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_b1c6a67dc17145e2a9c6addd8fe70dec_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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
    Finch.@finch_kernel function kernel_06af8d4519754b43b528c85889eb9f4c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_06af8d4519754b43b528c85889eb9f4c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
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
    glam_results = kernel_06af8d4519754b43b528c85889eb9f4c_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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
    Finch.@finch_kernel function kernel_2aa0831bcabe420ca6d48f3590d8b4bb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_2aa0831bcabe420ca6d48f3590d8b4bb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_2aa0831bcabe420ca6d48f3590d8b4bb_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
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
    Finch.@finch_kernel function kernel_72bd6428ec734c1aa3a7644a96e3e25c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_72bd6428ec734c1aa3a7644a96e3e25c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_72bd6428ec734c1aa3a7644a96e3e25c_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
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
    Finch.@finch_kernel function kernel_eb1df5a566044aa1a5fdf38276e5d296_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_eb1df5a566044aa1a5fdf38276e5d296(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_eb1df5a566044aa1a5fdf38276e5d296_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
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
    Finch.@finch_kernel function kernel_baf0ca79b8b549d6b79665c564eccdc4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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

function kernel_baf0ca79b8b549d6b79665c564eccdc4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_baf0ca79b8b549d6b79665c564eccdc4_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9)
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
    Finch.@finch_kernel function kernel_07b6cc21952448f68753d8178155be24_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := true
        v6[] := finch_size(v0,0)
        v7[] := finch_size(v0,1)
        return v1,v2,v0,v5,v6,v7,v3,v4
    end
end)

function kernel_07b6cc21952448f68753d8178155be24(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_07b6cc21952448f68753d8178155be24_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7)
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
    Finch.@finch_kernel function kernel_a90e767ef4fd4c1d838cefb0243e6b1d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := true
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v7,v0,v2,v3,v4,v8,v9,v5,v6
    end
end)

function kernel_a90e767ef4fd4c1d838cefb0243e6b1d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_a90e767ef4fd4c1d838cefb0243e6b1d_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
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
    Finch.@finch_kernel function kernel_891263652c2548349abf522ed4026209_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_891263652c2548349abf522ed4026209(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_891263652c2548349abf522ed4026209_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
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
    Finch.@finch_kernel function kernel_3d872abed5f84f95b1c488630ed38487_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v12[] := (v11[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v12,v6,v4,v7,v3,v8,v9,v10,v2
    end
end)

function kernel_3d872abed5f84f95b1c488630ed38487(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_3d872abed5f84f95b1c488630ed38487_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12)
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
    Finch.@finch_kernel function kernel_a2533703390549f989e197d96515b544_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_a2533703390549f989e197d96515b544(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_a2533703390549f989e197d96515b544_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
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
    Finch.@finch_kernel function kernel_cb44dd19db9f484ab1a12042a6b631c5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v3,v12,v11,v4,v2,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_cb44dd19db9f484ab1a12042a6b631c5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_cb44dd19db9f484ab1a12042a6b631c5_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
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
    Finch.@finch_kernel function kernel_4e60e979abde460696da19b0fedffcff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_4e60e979abde460696da19b0fedffcff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_4e60e979abde460696da19b0fedffcff_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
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
    Finch.@finch_kernel function kernel_d8732b97a16846fc93977e6cebfff65a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_d8732b97a16846fc93977e6cebfff65a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_d8732b97a16846fc93977e6cebfff65a_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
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
    Finch.@finch_kernel function kernel_bdae27ae23c040aa96304ef308a7e341_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_bdae27ae23c040aa96304ef308a7e341(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_bdae27ae23c040aa96304ef308a7e341_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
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
    Finch.@finch_kernel function kernel_7ea0dcf7147f41a0be335fddbcb0f708_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v11[] := (v10[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v11,v0,v4,v6,v7,v3,v8,v9,v2
    end
end)

function kernel_7ea0dcf7147f41a0be335fddbcb0f708(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7ea0dcf7147f41a0be335fddbcb0f708_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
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
    Finch.@finch_kernel function kernel_b9a67840ad64413bb47a1f605937e743_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_b9a67840ad64413bb47a1f605937e743(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_b9a67840ad64413bb47a1f605937e743_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 90
# arguments: ##D_new_new#19387_stored#19493 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_use_dense#19489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19387_to_sparse#19495 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_to_sparse#19495, ##D_new_new#19387_use_dense#19489, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_cb44dd19db9f484ab1a12042a6b631c5

# block kernel 91
# arguments: #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_use_dense#19489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_use_dense#19489, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_4e60e979abde460696da19b0fedffcff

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
    Finch.@finch_kernel function kernel_45aa973c3d984ccf9dc8cccbe5c0532d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_45aa973c3d984ccf9dc8cccbe5c0532d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_45aa973c3d984ccf9dc8cccbe5c0532d_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: ##D_new_new#19387_use_dense#19489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_bdae27ae23c040aa96304ef308a7e341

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
    Finch.@finch_kernel function kernel_f0c070ffcf294b69840fa98a1919e6b2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_f0c070ffcf294b69840fa98a1919e6b2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_f0c070ffcf294b69840fa98a1919e6b2_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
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
    Finch.@finch_kernel function kernel_eb0c7e359a0a494798bbd2db0a218fcf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min((v0[] * v1[]),(v2[] * v3[])),(finch_size(v4,0) * finch_size(v4,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v15,v8,v9,v10,v11,v4,v12,v13
    end
end)

function kernel_eb0c7e359a0a494798bbd2db0a218fcf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_eb0c7e359a0a494798bbd2db0a218fcf_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15)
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
    Finch.@finch_kernel function kernel_b954add159ed471bb4a550eb26dcaf07_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_b954add159ed471bb4a550eb26dcaf07(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_b954add159ed471bb4a550eb26dcaf07_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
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
    Finch.@finch_kernel function kernel_8da28765a087437791b6375a23b46018_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v3,v4,v5,v13,v12,v6,v7,v8,v9,v2,v10,v11
    end
end)

function kernel_8da28765a087437791b6375a23b46018(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_8da28765a087437791b6375a23b46018_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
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
    Finch.@finch_kernel function kernel_aa74281b9f1c4ed5b30af113fd28a25a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_aa74281b9f1c4ed5b30af113fd28a25a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_aa74281b9f1c4ed5b30af113fd28a25a_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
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
    Finch.@finch_kernel function kernel_4cb1848cf3fa44d7a9a2fbd49b1a0b50_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_4cb1848cf3fa44d7a9a2fbd49b1a0b50(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_4cb1848cf3fa44d7a9a2fbd49b1a0b50_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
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
    Finch.@finch_kernel function kernel_86e098e3f2364d4a9efccf605c05395e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_86e098e3f2364d4a9efccf605c05395e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_86e098e3f2364d4a9efccf605c05395e_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 101
# arguments: #D_stored#19467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_est#19471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_eb0c7e359a0a494798bbd2db0a218fcf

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
    Finch.@finch_kernel function kernel_5524dc39845a4895b477604ec4bffd6e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_5524dc39845a4895b477604ec4bffd6e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5524dc39845a4895b477604ec4bffd6e_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 103
# arguments: ##active#19374_stored#19472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19374_stored#19473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_to_sparse#19474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_to_sparse#19474, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_8da28765a087437791b6375a23b46018

# block kernel 104
# arguments: #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_aa74281b9f1c4ed5b30af113fd28a25a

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
    Finch.@finch_kernel function kernel_59ebf59a356e4f25b3f575934df8af4d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_59ebf59a356e4f25b3f575934df8af4d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_59ebf59a356e4f25b3f575934df8af4d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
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
    Finch.@finch_kernel function kernel_477af50228404ab7aaf60f36fc007d12_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_477af50228404ab7aaf60f36fc007d12(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_477af50228404ab7aaf60f36fc007d12_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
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
    Finch.@finch_kernel function kernel_ae4921674916469fa0459c486852b8fa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_ae4921674916469fa0459c486852b8fa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_ae4921674916469fa0459c486852b8fa_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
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
    Finch.@finch_kernel function kernel_927000c02c34407c9c7ca4566f93fab2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_927000c02c34407c9c7ca4566f93fab2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_927000c02c34407c9c7ca4566f93fab2_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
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
    Finch.@finch_kernel function kernel_e2dd1612dea145529a09bf258e5db0d8_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_e2dd1612dea145529a09bf258e5db0d8(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_e2dd1612dea145529a09bf258e5db0d8_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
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
    Finch.@finch_kernel function kernel_7cc3c6c1233d417fa28be3776e330c7c_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_7cc3c6c1233d417fa28be3776e330c7c(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_7cc3c6c1233d417fa28be3776e330c7c_scalars(glam_s_v0, v1, glam_s_v2)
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
    (_init_arg_19331, _init_arg_19332, G, S, ) = kernel_c23ba2bfe6034b958f19cbab15719ec9(S, G, _init_arg_19331, _init_arg_19332)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19331[]) * Int(_init_arg_19332[]))), Int(_init_arg_19332[])), Int(_init_arg_19331[])))
    _init_arg_19331 = glam_release!(_init_arg_19331, glam_args)
    _init_arg_19332 = glam_release!(_init_arg_19332, glam_args)
    D = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_19365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _condition_19366 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_19366, D, D_new, G, ) = kernel_2003cc8df8c3491b8ad039b3aab6deeb(S, G, D_new, D, _ok_19365, _condition_19366, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_19365 = glam_release!(_ok_19365, glam_args)
    if _condition_19366[]
        _condition_19366 = glam_release!(_condition_19366, glam_args)
        _delta_19333 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _start_19334 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_19336 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_19337 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_19333, _init_arg_19336, _init_arg_19337, _start_19334, D, G, ) = kernel_c266608452ae47a3a9749f9102d6f158(D, G, _delta_19333, _start_19334, _init_arg_19336, _init_arg_19337, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _D_bucket_19335 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19336[]) * Int(_init_arg_19337[]))), Int(_init_arg_19337[])), Int(_init_arg_19336[])))
        _init_arg_19336 = glam_release!(_init_arg_19336, glam_args)
        _init_arg_19337 = glam_release!(_init_arg_19337, glam_args)
        _ok_19344 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _condition_19364 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_D_bucket_19335, _condition_19364, _delta_19333, _start_19334, D, G, ) = kernel_19244d8fc709422c895ad41c127b578c(G, _delta_19333, _D_bucket_19335, _start_19334, D, _ok_19344, _condition_19364, finch_size(G, 0), finch_size(G, 1))
        _ok_19344 = glam_release!(_ok_19344, glam_args)
        if _condition_19364[]
            _condition_19364 = glam_release!(_condition_19364, glam_args)
            _init_arg_19350 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19351 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_19335, _delta_19333, _init_arg_19350, _init_arg_19351, _start_19334, D, G, ) = kernel_64487aa9e65f49da84729c1fdca2303f(D, _D_bucket_19335, _delta_19333, _start_19334, G, _init_arg_19350, _init_arg_19351)
            _D_reached_19349 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19350[]) * Int(_init_arg_19351[]))), Int(_init_arg_19351[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19350[]) + 1)), zeros(Bool, Int(_init_arg_19350[]) * Int(_init_arg_19351[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19350[])))
            _init_arg_19350 = glam_release!(_init_arg_19350, glam_args)
            _init_arg_19351 = glam_release!(_init_arg_19351, glam_args)
            _bucket_19345 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_19346 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_19352 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _init_arg_19377 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19378 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_19349, _bucket_19345, _condition_19352, _delta_19333, _init_arg_19377, _init_arg_19378, _start_19334, D, G, ) = kernel_56964b049776433a86c50e4fdf6188a5(_D_bucket_19335, _D_reached_19349, _delta_19333, _start_19334, D, G, _bucket_19345, _remaining_19346, _condition_19352, _init_arg_19377, _init_arg_19378)
            _D_bucket_19335 = glam_release!(_D_bucket_19335, glam_args)
            _remaining_19346 = glam_release!(_remaining_19346, glam_args)
            _active_19368 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19377[]) * Int(_init_arg_19378[]))), Int(_init_arg_19378[])), Int(_init_arg_19377[])))
            _init_arg_19377 = glam_release!(_init_arg_19377, glam_args)
            _init_arg_19378 = glam_release!(_init_arg_19378, glam_args)
            __active_19368_nnz_count_19397 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19368_nnz_count_19397 = glam_release!(__active_19368_nnz_count_19397, glam_args)
            _init_arg_19379 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19380 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_active_19368, _bucket_19345, _condition_19352, _delta_19333, _init_arg_19379, _init_arg_19380, _start_19334, D, G, ) = kernel_1f801b3254fd476aa85a2a5c15c6db88(_D_reached_19349, _active_19368, _bucket_19345, _condition_19352, _delta_19333, _start_19334, D, G, _init_arg_19379, _init_arg_19380)
            _D_reached_19349 = glam_release!(_D_reached_19349, glam_args)
            __D_reached_19349_new_19375 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19379[]) * Int(_init_arg_19380[]))), Int(_init_arg_19380[])), Int(_init_arg_19379[])))
            _init_arg_19379 = glam_release!(_init_arg_19379, glam_args)
            _init_arg_19380 = glam_release!(_init_arg_19380, glam_args)
            ___D_reached_19349_new_19375_nnz_count_19410 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19394 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19395 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_19349_new_19375, _bucket_19345, _condition_19352, _delta_19333, _init_arg_19394, _init_arg_19395, _start_19334, D, G, ) = kernel_b098219f0ec845bf9d18a1d0dae555d6(_active_19368, __D_reached_19349_new_19375, _bucket_19345, _condition_19352, _delta_19333, _start_19334, D, G, _init_arg_19394, _init_arg_19395)
            _active_19368 = glam_release!(_active_19368, glam_args)
            __active_19368_alt_19393 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19394[]) * Int(_init_arg_19395[]))), Int(_init_arg_19395[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19394[]) + 1)), zeros(Bool, Int(_init_arg_19394[]) * Int(_init_arg_19395[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19394[])))
            _init_arg_19394 = glam_release!(_init_arg_19394, glam_args)
            _init_arg_19395 = glam_release!(_init_arg_19395, glam_args)
            _init_arg_19407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_19349_new_19375, __active_19368_alt_19393, _bucket_19345, _condition_19352, _delta_19333, _init_arg_19407, _init_arg_19408, _start_19334, D, G, ) = kernel_f6d7a739d790496db9fd9dc2db5fccbc(__D_reached_19349_new_19375, __active_19368_alt_19393, _bucket_19345, _condition_19352, _delta_19333, _start_19334, D, G, _init_arg_19407, _init_arg_19408)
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
                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _changed_19376, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_nnz_count_19397, ) = kernel_be8592acecfe4c01bd073df071b9034e(_start_19334, _bucket_19345, _delta_19333, D, ___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, G, _lo_19347, _hi_19348, _active_19368, __D_bucket_19335_prev_19367, _changed_19376, __active_19368_in_dense_19396, ___D_reached_19349_new_19375_in_dense_19409, __active_19368_nnz_count_19397, finch_size(D, 0), finch_size(D, 1))
                while _changed_19376[]
                    _changed_19376 = glam_release!(_changed_19376, glam_args)
                    ___D_reached_19349_new_19375_in_dense_19409 = glam_release!(___D_reached_19349_new_19375_in_dense_19409, glam_args)
                    if __active_19368_in_dense_19396[]
                        __active_19368_in_dense_19396 = glam_release!(__active_19368_in_dense_19396, glam_args)
                        __active_19368_stored_19412 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 0)
                        __active_19368_stored_19413 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 1)
                        ___D_reached_19349_new_19375_est_19415 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_19349_new_19375_use_dense_19411 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_0ad403284ca24c13bea082e9e1017014(__active_19368_stored_19412, __active_19368_stored_19413, G, _G_stored_19414, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, ___D_reached_19349_new_19375_est_19415, ___D_reached_19349_new_19375_use_dense_19411)
                        ___D_reached_19349_new_19375_est_19415 = glam_release!(___D_reached_19349_new_19375_est_19415, glam_args)
                        __active_19368_stored_19412 = glam_release!(__active_19368_stored_19412, glam_args)
                        __active_19368_stored_19413 = glam_release!(__active_19368_stored_19413, glam_args)
                        if ___D_reached_19349_new_19375_use_dense_19411[]
                            ___D_reached_19349_new_19375_nnz_count_19410 = glam_release!(___D_reached_19349_new_19375_nnz_count_19410, glam_args)
                            __D_reached_19349_new_19375 = glam_release!(__D_reached_19349_new_19375, glam_args)
                            __D_reached_19349_new_19375 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_19368, 0), finch_size(G, 1), ))
                            ___D_reached_19349_new_19375_nnz_count_19410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_nnz_count_19410, ) = kernel_54a9e08c71724e4db368f61034e6b648(_active_19368, G, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, finch_size(_active_19368, 0), finch_size(_active_19368, 1), finch_size(G, 1))
                            ___D_reached_19349_new_19375_use_dense_19411 = glam_release!(___D_reached_19349_new_19375_use_dense_19411, glam_args)
                            ___D_reached_19349_new_19375_stored_19416 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 0)
                            ___D_reached_19349_new_19375_stored_19417 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 1)
                            ___D_reached_19349_new_19375_use_dense_19411 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_19349_new_19375_to_sparse_19418 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_to_sparse_19418, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_393885e3ad6e43818c22d2afdd624987(___D_reached_19349_new_19375_stored_19416, ___D_reached_19349_new_19375_stored_19417, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_use_dense_19411, ___D_reached_19349_new_19375_to_sparse_19418)
                            ___D_reached_19349_new_19375_stored_19416 = glam_release!(___D_reached_19349_new_19375_stored_19416, glam_args)
                            ___D_reached_19349_new_19375_stored_19417 = glam_release!(___D_reached_19349_new_19375_stored_19417, glam_args)
                            if ___D_reached_19349_new_19375_to_sparse_19418[]
                                ___D_reached_19349_new_19375_to_sparse_19418 = glam_release!(___D_reached_19349_new_19375_to_sparse_19418, glam_args)
                                ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
                                ___D_reached_19349_new_19375_alt_19406 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1), ))
                                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_8ba2eb404e194f5782dd2763cf6a8063(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_alt_19406, finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1))
                            else
                                ___D_reached_19349_new_19375_to_sparse_19418 = glam_release!(___D_reached_19349_new_19375_to_sparse_19418, glam_args)
                            end
                        else
                            ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
                            ___D_reached_19349_new_19375_alt_19406 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19368, 0), finch_size(G, 1), ))
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_6f100067911042be9dfbb97cb346fc54(_active_19368, G, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, ___D_reached_19349_new_19375_alt_19406, finch_size(_active_19368, 0), finch_size(_active_19368, 1), finch_size(G, 1))
                        end
                        ___D_reached_19349_new_19375_in_dense_19409 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_0e2cae3ee4b04de8a6c191306dfb5ab1(___D_reached_19349_new_19375_use_dense_19411, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_in_dense_19409)
                        ___D_reached_19349_new_19375_use_dense_19411 = glam_release!(___D_reached_19349_new_19375_use_dense_19411, glam_args)
                    else
                        __active_19368_in_dense_19396 = glam_release!(__active_19368_in_dense_19396, glam_args)
                        ___active_19368_alt_19393_stored_19420 = glam_dimension_size(__active_19368_alt_19393, 1)
                        ___D_reached_19349_new_19375_est_19422 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_19349_new_19375_use_dense_19419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_562e795f2a4447e8a50aec5d09788b76(__active_19368_alt_19393, ___active_19368_alt_19393_stored_19420, G, _G_stored_19421, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, _G_stored_19414, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, ___D_reached_19349_new_19375_est_19422, ___D_reached_19349_new_19375_use_dense_19419)
                        ___D_reached_19349_new_19375_est_19422 = glam_release!(___D_reached_19349_new_19375_est_19422, glam_args)
                        ___active_19368_alt_19393_stored_19420 = glam_release!(___active_19368_alt_19393_stored_19420, glam_args)
                        if ___D_reached_19349_new_19375_use_dense_19419[]
                            ___D_reached_19349_new_19375_nnz_count_19410 = glam_release!(___D_reached_19349_new_19375_nnz_count_19410, glam_args)
                            __D_reached_19349_new_19375 = glam_release!(__D_reached_19349_new_19375, glam_args)
                            __D_reached_19349_new_19375 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_19368_alt_19393, 0), finch_size(G, 1), ))
                            ___D_reached_19349_new_19375_nnz_count_19410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_nnz_count_19410, ) = kernel_46df16161e1f4d688bc1176a15ccb61e(__active_19368_alt_19393, G, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, finch_size(__active_19368_alt_19393, 0), finch_size(__active_19368_alt_19393, 1), finch_size(G, 1))
                            ___D_reached_19349_new_19375_use_dense_19419 = glam_release!(___D_reached_19349_new_19375_use_dense_19419, glam_args)
                            ___D_reached_19349_new_19375_stored_19423 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 0)
                            ___D_reached_19349_new_19375_stored_19424 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 1)
                            ___D_reached_19349_new_19375_use_dense_19419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_19349_new_19375_to_sparse_19425 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_to_sparse_19425, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_393885e3ad6e43818c22d2afdd624987(___D_reached_19349_new_19375_stored_19423, ___D_reached_19349_new_19375_stored_19424, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_use_dense_19419, ___D_reached_19349_new_19375_to_sparse_19425)
                            ___D_reached_19349_new_19375_stored_19423 = glam_release!(___D_reached_19349_new_19375_stored_19423, glam_args)
                            ___D_reached_19349_new_19375_stored_19424 = glam_release!(___D_reached_19349_new_19375_stored_19424, glam_args)
                            if ___D_reached_19349_new_19375_to_sparse_19425[]
                                ___D_reached_19349_new_19375_to_sparse_19425 = glam_release!(___D_reached_19349_new_19375_to_sparse_19425, glam_args)
                                ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
                                ___D_reached_19349_new_19375_alt_19406 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1), ))
                                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_8ba2eb404e194f5782dd2763cf6a8063(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_alt_19406, finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1))
                            else
                                ___D_reached_19349_new_19375_to_sparse_19425 = glam_release!(___D_reached_19349_new_19375_to_sparse_19425, glam_args)
                            end
                        else
                            ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
                            ___D_reached_19349_new_19375_alt_19406 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19368_alt_19393, 0), finch_size(G, 1), ))
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_76d05a635e924aa5994220640df7bc27(__active_19368_alt_19393, G, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, ___D_reached_19349_new_19375_alt_19406, finch_size(__active_19368_alt_19393, 0), finch_size(__active_19368_alt_19393, 1), finch_size(G, 1))
                        end
                        ___D_reached_19349_new_19375_in_dense_19409 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_0e2cae3ee4b04de8a6c191306dfb5ab1(___D_reached_19349_new_19375_use_dense_19419, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_in_dense_19409)
                        ___D_reached_19349_new_19375_use_dense_19419 = glam_release!(___D_reached_19349_new_19375_use_dense_19419, glam_args)
                    end
                    if ___D_reached_19349_new_19375_in_dense_19409[]
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_0b1cad04301548c28e883bd64f1483f2(D, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, G, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_19349_new_19375_stored_19399 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 0)
                        ___D_reached_19349_new_19375_stored_19400 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 1)
                        __active_19368_est_19401 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_19368_use_dense_19398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_31258dd10f9d4b5f87b2278b0e46daaf(___D_reached_19349_new_19375_stored_19399, ___D_reached_19349_new_19375_stored_19400, _active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_est_19401, __active_19368_use_dense_19398)
                        ___D_reached_19349_new_19375_stored_19399 = glam_release!(___D_reached_19349_new_19375_stored_19399, glam_args)
                        ___D_reached_19349_new_19375_stored_19400 = glam_release!(___D_reached_19349_new_19375_stored_19400, glam_args)
                        __active_19368_est_19401 = glam_release!(__active_19368_est_19401, glam_args)
                        if __active_19368_use_dense_19398[]
                            __active_19368_nnz_count_19397 = glam_release!(__active_19368_nnz_count_19397, glam_args)
                            _active_19368 = glam_release!(_active_19368, glam_args)
                            _active_19368 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1), ))
                            __active_19368_nnz_count_19397 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_nnz_count_19397, ) = kernel_e1eba831b1204413ab2208971da1e295(__D_reached_19349_new_19375, __D_bucket_19335_prev_19367, D, _lo_19347, _hi_19348, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, G, _active_19368, __active_19368_nnz_count_19397, finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1))
                            __active_19368_use_dense_19398 = glam_release!(__active_19368_use_dense_19398, glam_args)
                            __active_19368_stored_19402 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 0)
                            __active_19368_stored_19403 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 1)
                            __active_19368_use_dense_19398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_19368_to_sparse_19404 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_to_sparse_19404, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_799e674a0b844047b6c9dad9b89d4cf6(__active_19368_stored_19402, __active_19368_stored_19403, _active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_use_dense_19398, __active_19368_to_sparse_19404)
                            __active_19368_stored_19402 = glam_release!(__active_19368_stored_19402, glam_args)
                            __active_19368_stored_19403 = glam_release!(__active_19368_stored_19403, glam_args)
                            if __active_19368_to_sparse_19404[]
                                __active_19368_to_sparse_19404 = glam_release!(__active_19368_to_sparse_19404, glam_args)
                                __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
                                __active_19368_alt_19393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19368, 0), finch_size(_active_19368, 1), ))
                                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_f7a349863ab144a6a43721871e7bd549(_active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_alt_19393, finch_size(_active_19368, 0), finch_size(_active_19368, 1))
                            else
                                __active_19368_to_sparse_19404 = glam_release!(__active_19368_to_sparse_19404, glam_args)
                            end
                        else
                            __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
                            __active_19368_alt_19393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1), ))
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_5a76bb5d843746c08bdd843fbe7b2fa6(__D_reached_19349_new_19375, __D_bucket_19335_prev_19367, D, _lo_19347, _hi_19348, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _start_19334, G, __active_19368_alt_19393, finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1))
                        end
                    else
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_94f3b600da1244b283eb94d8b21963d7(D, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, G, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_19349_new_19375_stored_19399 = glam_dimension_size(___D_reached_19349_new_19375_alt_19406, 0)
                        ___D_reached_19349_new_19375_stored_19400 = glam_dimension_size(___D_reached_19349_new_19375_alt_19406, 1)
                        __active_19368_est_19401 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_19368_use_dense_19398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_31258dd10f9d4b5f87b2278b0e46daaf(___D_reached_19349_new_19375_stored_19399, ___D_reached_19349_new_19375_stored_19400, _active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_est_19401, __active_19368_use_dense_19398)
                        ___D_reached_19349_new_19375_stored_19399 = glam_release!(___D_reached_19349_new_19375_stored_19399, glam_args)
                        ___D_reached_19349_new_19375_stored_19400 = glam_release!(___D_reached_19349_new_19375_stored_19400, glam_args)
                        __active_19368_est_19401 = glam_release!(__active_19368_est_19401, glam_args)
                        if __active_19368_use_dense_19398[]
                            __active_19368_nnz_count_19397 = glam_release!(__active_19368_nnz_count_19397, glam_args)
                            _active_19368 = glam_release!(_active_19368, glam_args)
                            _active_19368 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1), ))
                            __active_19368_nnz_count_19397 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_nnz_count_19397, ) = kernel_24186b8fea874a76b99dd424b7740a7b(___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, D, _lo_19347, _hi_19348, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, G, _active_19368, __active_19368_nnz_count_19397, finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1))
                            __active_19368_use_dense_19398 = glam_release!(__active_19368_use_dense_19398, glam_args)
                            __active_19368_stored_19402 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 0)
                            __active_19368_stored_19403 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 1)
                            __active_19368_use_dense_19398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_19368_to_sparse_19404 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_to_sparse_19404, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_799e674a0b844047b6c9dad9b89d4cf6(__active_19368_stored_19402, __active_19368_stored_19403, _active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_use_dense_19398, __active_19368_to_sparse_19404)
                            __active_19368_stored_19402 = glam_release!(__active_19368_stored_19402, glam_args)
                            __active_19368_stored_19403 = glam_release!(__active_19368_stored_19403, glam_args)
                            if __active_19368_to_sparse_19404[]
                                __active_19368_to_sparse_19404 = glam_release!(__active_19368_to_sparse_19404, glam_args)
                                __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
                                __active_19368_alt_19393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19368, 0), finch_size(_active_19368, 1), ))
                                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_f7a349863ab144a6a43721871e7bd549(_active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_alt_19393, finch_size(_active_19368, 0), finch_size(_active_19368, 1))
                            else
                                __active_19368_to_sparse_19404 = glam_release!(__active_19368_to_sparse_19404, glam_args)
                            end
                        else
                            __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
                            __active_19368_alt_19393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1), ))
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_bc541edb8f83460aa8f2a27c44f0eeec(___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, D, _lo_19347, _hi_19348, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _start_19334, G, __active_19368_alt_19393, finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1))
                        end
                    end
                    __active_19368_in_dense_19396 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_890e66af4a4b4b858b18c0bd1f3d5173(__active_19368_use_dense_19398, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_in_dense_19396)
                    if __active_19368_use_dense_19398[]
                        __active_19368_use_dense_19398 = glam_release!(__active_19368_use_dense_19398, glam_args)
                        _changed_19376 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _changed_19376, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_73109b460a764e1fa19b98b64f0cc3a9(_active_19368, D, _lo_19347, _hi_19348, __D_bucket_19335_prev_19367, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, G, _changed_19376, finch_size(_active_19368, 0), finch_size(_active_19368, 1))
                    else
                        __active_19368_use_dense_19398 = glam_release!(__active_19368_use_dense_19398, glam_args)
                        _changed_19376 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _changed_19376, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_aca5af421c164304b88186ed968d3f01(__active_19368_alt_19393, D, _lo_19347, _hi_19348, __D_bucket_19335_prev_19367, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _start_19334, G, _changed_19376, finch_size(__active_19368_alt_19393, 0), finch_size(__active_19368_alt_19393, 1))
                    end
                end
                _changed_19376 = glam_release!(_changed_19376, glam_args)
                __active_19368_in_alt_19405 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_alt_19405, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, ) = kernel_9c26a942ae954fe5b79f1c7c0bc13fb6(__active_19368_in_dense_19396, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, __active_19368_in_alt_19405)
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
                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_alt_19426, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, ) = kernel_5c2de06d72f74f30b7f5532e0d1265ec(___D_reached_19349_new_19375_in_dense_19409, ___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, ___D_reached_19349_new_19375_in_alt_19426)
                ___D_reached_19349_new_19375_in_dense_19409 = glam_release!(___D_reached_19349_new_19375_in_dense_19409, glam_args)
                if ___D_reached_19349_new_19375_in_alt_19426[]
                    ___D_reached_19349_new_19375_in_alt_19426 = glam_release!(___D_reached_19349_new_19375_in_alt_19426, glam_args)
                    ___D_reached_19349_new_19375_nnz_count_19410 = glam_release!(___D_reached_19349_new_19375_nnz_count_19410, glam_args)
                    __D_reached_19349_new_19375 = glam_release!(__D_reached_19349_new_19375, glam_args)
                    __D_reached_19349_new_19375 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1), ))
                    ___D_reached_19349_new_19375_nnz_count_19410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, ___D_reached_19349_new_19375_nnz_count_19410, ) = kernel_f638976726ce45bda096459ee3159697(___D_reached_19349_new_19375_alt_19406, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1))
                else
                    ___D_reached_19349_new_19375_in_alt_19426 = glam_release!(___D_reached_19349_new_19375_in_alt_19426, glam_args)
                end
                _remaining_19346 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_19352 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _condition_19352, _delta_19333, _start_19334, D, G, ) = kernel_56ae87f8c6d2480abb534b63bb24a450(_bucket_19345, D, _start_19334, _delta_19333, ___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, G, _remaining_19346, _condition_19352, finch_size(D, 0), finch_size(D, 1))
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
            (_D_bucket_19335, _G_H_19341, _G_L_19338, _delta_19333, _init_arg_19358, _init_arg_19359, _start_19334, D, ) = kernel_620c765f0e834a96b51ca2aa1caa4130(_delta_19333, G, D, _D_bucket_19335, _start_19334, _G_L_19338, _G_H_19341, _init_arg_19358, _init_arg_19359, finch_size(G, 0), finch_size(G, 1))
            _D_reached_19357 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19358[]) * Int(_init_arg_19359[]))), Int(_init_arg_19359[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19358[]) + 1)), zeros(Bool, Int(_init_arg_19358[]) * Int(_init_arg_19359[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19358[])))
            _init_arg_19358 = glam_release!(_init_arg_19358, glam_args)
            _init_arg_19359 = glam_release!(_init_arg_19359, glam_args)
            _bucket_19353 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_19354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_19363 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _init_arg_19383 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19384 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_19357, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _init_arg_19383, _init_arg_19384, _start_19334, D, ) = kernel_5dcf68126d414a22b0b1c56f7f111c8d(_D_bucket_19335, _D_reached_19357, _G_H_19341, _G_L_19338, _delta_19333, _start_19334, D, _bucket_19353, _remaining_19354, _condition_19363, _init_arg_19383, _init_arg_19384)
            _D_bucket_19335 = glam_release!(_D_bucket_19335, glam_args)
            _remaining_19354 = glam_release!(_remaining_19354, glam_args)
            _active_19370 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19383[]) * Int(_init_arg_19384[]))), Int(_init_arg_19384[])), Int(_init_arg_19383[])))
            _init_arg_19383 = glam_release!(_init_arg_19383, glam_args)
            _init_arg_19384 = glam_release!(_init_arg_19384, glam_args)
            __active_19370_nnz_count_19431 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19370_nnz_count_19431 = glam_release!(__active_19370_nnz_count_19431, glam_args)
            _init_arg_19385 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19386 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _condition_19363, _delta_19333, _init_arg_19385, _init_arg_19386, _start_19334, D, ) = kernel_b73ff985849048489ed324c2d41efbb4(_D_reached_19357, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _condition_19363, _delta_19333, _start_19334, D, _init_arg_19385, _init_arg_19386)
            _D_reached_19357 = glam_release!(_D_reached_19357, glam_args)
            __D_reached_19357_new_19381 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19385[]) * Int(_init_arg_19386[]))), Int(_init_arg_19386[])), Int(_init_arg_19385[])))
            _init_arg_19385 = glam_release!(_init_arg_19385, glam_args)
            _init_arg_19386 = glam_release!(_init_arg_19386, glam_args)
            ___D_reached_19357_new_19381_nnz_count_19444 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19428 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_19357_new_19381, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _init_arg_19428, _init_arg_19429, _start_19334, D, ) = kernel_bea4c87455a3426d89680bc63aea60ca(_active_19370, __D_reached_19357_new_19381, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _start_19334, D, _init_arg_19428, _init_arg_19429)
            _active_19370 = glam_release!(_active_19370, glam_args)
            __active_19370_alt_19427 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19428[]) * Int(_init_arg_19429[]))), Int(_init_arg_19429[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19428[]) + 1)), zeros(Bool, Int(_init_arg_19428[]) * Int(_init_arg_19429[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19428[])))
            _init_arg_19428 = glam_release!(_init_arg_19428, glam_args)
            _init_arg_19429 = glam_release!(_init_arg_19429, glam_args)
            _init_arg_19441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19442 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_19357_new_19381, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _init_arg_19441, _init_arg_19442, _start_19334, D, ) = kernel_43f70fd9bfff4fae9976239b51a4b8a6(__D_reached_19357_new_19381, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _start_19334, D, _init_arg_19441, _init_arg_19442)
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
                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _changed_19382, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_nnz_count_19431, ) = kernel_13378306b7284a949fd18509b1f3fe3f(_start_19334, _bucket_19353, _delta_19333, D, ___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _lo_19355, _hi_19356, _active_19370, __D_bucket_19335_prev_19369, _changed_19382, __active_19370_in_dense_19430, ___D_reached_19357_new_19381_in_dense_19443, __active_19370_nnz_count_19431, finch_size(D, 0), finch_size(D, 1))
                while _changed_19382[]
                    _changed_19382 = glam_release!(_changed_19382, glam_args)
                    ___D_reached_19357_new_19381_in_dense_19443 = glam_release!(___D_reached_19357_new_19381_in_dense_19443, glam_args)
                    if __active_19370_in_dense_19430[]
                        __active_19370_in_dense_19430 = glam_release!(__active_19370_in_dense_19430, glam_args)
                        __active_19370_stored_19446 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 0)
                        __active_19370_stored_19447 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 1)
                        ___D_reached_19357_new_19381_est_19449 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_19357_new_19381_use_dense_19445 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_dca58d017895481da3e71a2e28a3befe(__active_19370_stored_19446, __active_19370_stored_19447, _G_L_19338, __G_L_19338_stored_19448, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_est_19449, ___D_reached_19357_new_19381_use_dense_19445)
                        ___D_reached_19357_new_19381_est_19449 = glam_release!(___D_reached_19357_new_19381_est_19449, glam_args)
                        __active_19370_stored_19446 = glam_release!(__active_19370_stored_19446, glam_args)
                        __active_19370_stored_19447 = glam_release!(__active_19370_stored_19447, glam_args)
                        if ___D_reached_19357_new_19381_use_dense_19445[]
                            ___D_reached_19357_new_19381_nnz_count_19444 = glam_release!(___D_reached_19357_new_19381_nnz_count_19444, glam_args)
                            __D_reached_19357_new_19381 = glam_release!(__D_reached_19357_new_19381, glam_args)
                            __D_reached_19357_new_19381 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_19370, 0), finch_size(_G_L_19338, 1), ))
                            ___D_reached_19357_new_19381_nnz_count_19444 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_nnz_count_19444, ) = kernel_7c936eae993f42f09461582a884c1e27(_active_19370, _G_L_19338, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, finch_size(_active_19370, 0), finch_size(_active_19370, 1), finch_size(_G_L_19338, 1))
                            ___D_reached_19357_new_19381_use_dense_19445 = glam_release!(___D_reached_19357_new_19381_use_dense_19445, glam_args)
                            ___D_reached_19357_new_19381_stored_19450 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 0)
                            ___D_reached_19357_new_19381_stored_19451 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 1)
                            ___D_reached_19357_new_19381_use_dense_19445 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_19357_new_19381_to_sparse_19452 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_to_sparse_19452, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_15825a042d304a2a86f09f9ee62f0f60(___D_reached_19357_new_19381_stored_19450, ___D_reached_19357_new_19381_stored_19451, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_use_dense_19445, ___D_reached_19357_new_19381_to_sparse_19452)
                            ___D_reached_19357_new_19381_stored_19450 = glam_release!(___D_reached_19357_new_19381_stored_19450, glam_args)
                            ___D_reached_19357_new_19381_stored_19451 = glam_release!(___D_reached_19357_new_19381_stored_19451, glam_args)
                            if ___D_reached_19357_new_19381_to_sparse_19452[]
                                ___D_reached_19357_new_19381_to_sparse_19452 = glam_release!(___D_reached_19357_new_19381_to_sparse_19452, glam_args)
                                ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
                                ___D_reached_19357_new_19381_alt_19440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1), ))
                                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_cb73a9dace2f41baaec4d1f9832e6fd0(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_alt_19440, finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1))
                            else
                                ___D_reached_19357_new_19381_to_sparse_19452 = glam_release!(___D_reached_19357_new_19381_to_sparse_19452, glam_args)
                            end
                        else
                            ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
                            ___D_reached_19357_new_19381_alt_19440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19370, 0), finch_size(_G_L_19338, 1), ))
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_04c47745111f42aca63092aa5a4c4514(_active_19370, _G_L_19338, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_alt_19440, finch_size(_active_19370, 0), finch_size(_active_19370, 1), finch_size(_G_L_19338, 1))
                        end
                        ___D_reached_19357_new_19381_in_dense_19443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_7d362cd8e6fb488395b71ab62c457665(___D_reached_19357_new_19381_use_dense_19445, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_in_dense_19443)
                        ___D_reached_19357_new_19381_use_dense_19445 = glam_release!(___D_reached_19357_new_19381_use_dense_19445, glam_args)
                    else
                        __active_19370_in_dense_19430 = glam_release!(__active_19370_in_dense_19430, glam_args)
                        ___active_19370_alt_19427_stored_19454 = glam_dimension_size(__active_19370_alt_19427, 1)
                        ___D_reached_19357_new_19381_est_19456 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_19357_new_19381_use_dense_19453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_0d6150c3820a4fcda156917b36c4c9c3(__active_19370_alt_19427, ___active_19370_alt_19427_stored_19454, _G_L_19338, __G_L_19338_stored_19455, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, _G_H_19341, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_est_19456, ___D_reached_19357_new_19381_use_dense_19453)
                        ___D_reached_19357_new_19381_est_19456 = glam_release!(___D_reached_19357_new_19381_est_19456, glam_args)
                        ___active_19370_alt_19427_stored_19454 = glam_release!(___active_19370_alt_19427_stored_19454, glam_args)
                        if ___D_reached_19357_new_19381_use_dense_19453[]
                            ___D_reached_19357_new_19381_nnz_count_19444 = glam_release!(___D_reached_19357_new_19381_nnz_count_19444, glam_args)
                            __D_reached_19357_new_19381 = glam_release!(__D_reached_19357_new_19381, glam_args)
                            __D_reached_19357_new_19381 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_19370_alt_19427, 0), finch_size(_G_L_19338, 1), ))
                            ___D_reached_19357_new_19381_nnz_count_19444 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_nnz_count_19444, ) = kernel_de18a75b44964b01ae59465221cb4c2a(__active_19370_alt_19427, _G_L_19338, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, _G_H_19341, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, finch_size(__active_19370_alt_19427, 0), finch_size(__active_19370_alt_19427, 1), finch_size(_G_L_19338, 1))
                            ___D_reached_19357_new_19381_use_dense_19453 = glam_release!(___D_reached_19357_new_19381_use_dense_19453, glam_args)
                            ___D_reached_19357_new_19381_stored_19457 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 0)
                            ___D_reached_19357_new_19381_stored_19458 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 1)
                            ___D_reached_19357_new_19381_use_dense_19453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_19357_new_19381_to_sparse_19459 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_to_sparse_19459, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_15825a042d304a2a86f09f9ee62f0f60(___D_reached_19357_new_19381_stored_19457, ___D_reached_19357_new_19381_stored_19458, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_use_dense_19453, ___D_reached_19357_new_19381_to_sparse_19459)
                            ___D_reached_19357_new_19381_stored_19457 = glam_release!(___D_reached_19357_new_19381_stored_19457, glam_args)
                            ___D_reached_19357_new_19381_stored_19458 = glam_release!(___D_reached_19357_new_19381_stored_19458, glam_args)
                            if ___D_reached_19357_new_19381_to_sparse_19459[]
                                ___D_reached_19357_new_19381_to_sparse_19459 = glam_release!(___D_reached_19357_new_19381_to_sparse_19459, glam_args)
                                ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
                                ___D_reached_19357_new_19381_alt_19440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1), ))
                                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_cb73a9dace2f41baaec4d1f9832e6fd0(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_alt_19440, finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1))
                            else
                                ___D_reached_19357_new_19381_to_sparse_19459 = glam_release!(___D_reached_19357_new_19381_to_sparse_19459, glam_args)
                            end
                        else
                            ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
                            ___D_reached_19357_new_19381_alt_19440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19370_alt_19427, 0), finch_size(_G_L_19338, 1), ))
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_0c75dba3df6a419da35369ff438073be(__active_19370_alt_19427, _G_L_19338, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, _G_H_19341, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_alt_19440, finch_size(__active_19370_alt_19427, 0), finch_size(__active_19370_alt_19427, 1), finch_size(_G_L_19338, 1))
                        end
                        ___D_reached_19357_new_19381_in_dense_19443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_7d362cd8e6fb488395b71ab62c457665(___D_reached_19357_new_19381_use_dense_19453, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_in_dense_19443)
                        ___D_reached_19357_new_19381_use_dense_19453 = glam_release!(___D_reached_19357_new_19381_use_dense_19453, glam_args)
                    end
                    if ___D_reached_19357_new_19381_in_dense_19443[]
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_0fe9dc015bc243c6847d1e5c3b110bf8(D, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_19357_new_19381_stored_19433 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 0)
                        ___D_reached_19357_new_19381_stored_19434 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 1)
                        __active_19370_est_19435 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_19370_use_dense_19432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_fe015e2524564d8486b7546cd6ead8d5(___D_reached_19357_new_19381_stored_19433, ___D_reached_19357_new_19381_stored_19434, _active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_est_19435, __active_19370_use_dense_19432)
                        ___D_reached_19357_new_19381_stored_19433 = glam_release!(___D_reached_19357_new_19381_stored_19433, glam_args)
                        ___D_reached_19357_new_19381_stored_19434 = glam_release!(___D_reached_19357_new_19381_stored_19434, glam_args)
                        __active_19370_est_19435 = glam_release!(__active_19370_est_19435, glam_args)
                        if __active_19370_use_dense_19432[]
                            __active_19370_nnz_count_19431 = glam_release!(__active_19370_nnz_count_19431, glam_args)
                            _active_19370 = glam_release!(_active_19370, glam_args)
                            _active_19370 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1), ))
                            __active_19370_nnz_count_19431 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_nnz_count_19431, ) = kernel_cee70f4d9c5e444790cca6e1c41b8fa9(__D_reached_19357_new_19381, __D_bucket_19335_prev_19369, D, _lo_19355, _hi_19356, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _start_19334, _active_19370, __active_19370_nnz_count_19431, finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1))
                            __active_19370_use_dense_19432 = glam_release!(__active_19370_use_dense_19432, glam_args)
                            __active_19370_stored_19436 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 0)
                            __active_19370_stored_19437 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 1)
                            __active_19370_use_dense_19432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_19370_to_sparse_19438 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_to_sparse_19438, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_116cc4dc10324b258ddbb7a2b71d57fd(__active_19370_stored_19436, __active_19370_stored_19437, _active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_use_dense_19432, __active_19370_to_sparse_19438)
                            __active_19370_stored_19436 = glam_release!(__active_19370_stored_19436, glam_args)
                            __active_19370_stored_19437 = glam_release!(__active_19370_stored_19437, glam_args)
                            if __active_19370_to_sparse_19438[]
                                __active_19370_to_sparse_19438 = glam_release!(__active_19370_to_sparse_19438, glam_args)
                                __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
                                __active_19370_alt_19427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19370, 0), finch_size(_active_19370, 1), ))
                                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_88de32ea5d2a4b9f8fa88bc2fea1c7a7(_active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_alt_19427, finch_size(_active_19370, 0), finch_size(_active_19370, 1))
                            else
                                __active_19370_to_sparse_19438 = glam_release!(__active_19370_to_sparse_19438, glam_args)
                            end
                        else
                            __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
                            __active_19370_alt_19427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1), ))
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_2c771d012e3e41d4b59a723eead84ada(__D_reached_19357_new_19381, __D_bucket_19335_prev_19369, D, _lo_19355, _hi_19356, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _start_19334, __active_19370_alt_19427, finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1))
                        end
                    else
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_bd9bbda38cce4287b179ee6f9ac9aaba(D, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_19357_new_19381_stored_19433 = glam_dimension_size(___D_reached_19357_new_19381_alt_19440, 0)
                        ___D_reached_19357_new_19381_stored_19434 = glam_dimension_size(___D_reached_19357_new_19381_alt_19440, 1)
                        __active_19370_est_19435 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_19370_use_dense_19432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_fe015e2524564d8486b7546cd6ead8d5(___D_reached_19357_new_19381_stored_19433, ___D_reached_19357_new_19381_stored_19434, _active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_est_19435, __active_19370_use_dense_19432)
                        ___D_reached_19357_new_19381_stored_19433 = glam_release!(___D_reached_19357_new_19381_stored_19433, glam_args)
                        ___D_reached_19357_new_19381_stored_19434 = glam_release!(___D_reached_19357_new_19381_stored_19434, glam_args)
                        __active_19370_est_19435 = glam_release!(__active_19370_est_19435, glam_args)
                        if __active_19370_use_dense_19432[]
                            __active_19370_nnz_count_19431 = glam_release!(__active_19370_nnz_count_19431, glam_args)
                            _active_19370 = glam_release!(_active_19370, glam_args)
                            _active_19370 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1), ))
                            __active_19370_nnz_count_19431 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_nnz_count_19431, ) = kernel_b5be7b4a5adf4d85a8c7041333938e86(___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, D, _lo_19355, _hi_19356, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _start_19334, _active_19370, __active_19370_nnz_count_19431, finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1))
                            __active_19370_use_dense_19432 = glam_release!(__active_19370_use_dense_19432, glam_args)
                            __active_19370_stored_19436 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 0)
                            __active_19370_stored_19437 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 1)
                            __active_19370_use_dense_19432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_19370_to_sparse_19438 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_to_sparse_19438, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_116cc4dc10324b258ddbb7a2b71d57fd(__active_19370_stored_19436, __active_19370_stored_19437, _active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_use_dense_19432, __active_19370_to_sparse_19438)
                            __active_19370_stored_19436 = glam_release!(__active_19370_stored_19436, glam_args)
                            __active_19370_stored_19437 = glam_release!(__active_19370_stored_19437, glam_args)
                            if __active_19370_to_sparse_19438[]
                                __active_19370_to_sparse_19438 = glam_release!(__active_19370_to_sparse_19438, glam_args)
                                __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
                                __active_19370_alt_19427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19370, 0), finch_size(_active_19370, 1), ))
                                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_88de32ea5d2a4b9f8fa88bc2fea1c7a7(_active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_alt_19427, finch_size(_active_19370, 0), finch_size(_active_19370, 1))
                            else
                                __active_19370_to_sparse_19438 = glam_release!(__active_19370_to_sparse_19438, glam_args)
                            end
                        else
                            __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
                            __active_19370_alt_19427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1), ))
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_a352260b96b142f798d5004d20a49d5e(___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, D, _lo_19355, _hi_19356, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _start_19334, __active_19370_alt_19427, finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1))
                        end
                    end
                    __active_19370_in_dense_19430 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_43164d6e24d2417eb04d8a509557194b(__active_19370_use_dense_19432, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_in_dense_19430)
                    if __active_19370_use_dense_19432[]
                        __active_19370_use_dense_19432 = glam_release!(__active_19370_use_dense_19432, glam_args)
                        _changed_19382 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _changed_19382, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_0cb98c26d26b4efbb89f240254bbf1c7(_active_19370, D, _lo_19355, _hi_19356, __D_bucket_19335_prev_19369, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _start_19334, _changed_19382, finch_size(_active_19370, 0), finch_size(_active_19370, 1))
                    else
                        __active_19370_use_dense_19432 = glam_release!(__active_19370_use_dense_19432, glam_args)
                        _changed_19382 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _changed_19382, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_b1c6a67dc17145e2a9c6addd8fe70dec(__active_19370_alt_19427, D, _lo_19355, _hi_19356, __D_bucket_19335_prev_19369, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _start_19334, _changed_19382, finch_size(__active_19370_alt_19427, 0), finch_size(__active_19370_alt_19427, 1))
                    end
                end
                _changed_19382 = glam_release!(_changed_19382, glam_args)
                __active_19370_in_alt_19439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_alt_19439, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_06af8d4519754b43b528c85889eb9f4c(__active_19370_in_dense_19430, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_in_alt_19439)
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
                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_alt_19460, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_2aa0831bcabe420ca6d48f3590d8b4bb(___D_reached_19357_new_19381_in_dense_19443, ___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_in_alt_19460)
                ___D_reached_19357_new_19381_in_dense_19443 = glam_release!(___D_reached_19357_new_19381_in_dense_19443, glam_args)
                if ___D_reached_19357_new_19381_in_alt_19460[]
                    ___D_reached_19357_new_19381_in_alt_19460 = glam_release!(___D_reached_19357_new_19381_in_alt_19460, glam_args)
                    ___D_reached_19357_new_19381_nnz_count_19444 = glam_release!(___D_reached_19357_new_19381_nnz_count_19444, glam_args)
                    __D_reached_19357_new_19381 = glam_release!(__D_reached_19357_new_19381, glam_args)
                    __D_reached_19357_new_19381 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1), ))
                    ___D_reached_19357_new_19381_nnz_count_19444 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_nnz_count_19444, ) = kernel_72bd6428ec734c1aa3a7644a96e3e25c(___D_reached_19357_new_19381_alt_19440, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1))
                else
                    ___D_reached_19357_new_19381_in_alt_19460 = glam_release!(___D_reached_19357_new_19381_in_alt_19460, glam_args)
                end
                _D_bucket_19335 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_19360 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_19354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_19363 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _start_19334, D, ) = kernel_eb1df5a566044aa1a5fdf38276e5d296(D, _lo_19355, _hi_19356, _G_H_19341, _bucket_19353, _start_19334, _delta_19333, ___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_L_19338, _D_bucket_19335, _D_reached_heavy_19360, _remaining_19354, _condition_19363, finch_size(D, 0), finch_size(D, 1))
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
        (_D_prev_19373, _active_19374, _init_arg_19391, _init_arg_19392, D, G, __active_19374_nnz_count_19465, ) = kernel_baf0ca79b8b549d6b79665c564eccdc4(D, D_new, G, _active_19374, _D_prev_19373, _init_arg_19391, _init_arg_19392, __active_19374_nnz_count_19465, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_19387 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19391[]) * Int(_init_arg_19392[]))), Int(_init_arg_19392[])), Int(_init_arg_19391[])))
        _init_arg_19391 = glam_release!(_init_arg_19391, glam_args)
        _init_arg_19392 = glam_release!(_init_arg_19392, glam_args)
        __D_new_new_19387_nnz_count_19480 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_19388 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_19462 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_19463 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_new_new_19387, _D_prev_19373, _active_19374, _changed_19388, _init_arg_19462, _init_arg_19463, D, G, ) = kernel_07b6cc21952448f68753d8178155be24(_active_19374, _D_new_new_19387, _D_prev_19373, D, G, _changed_19388, _init_arg_19462, _init_arg_19463)
        __active_19374_alt_19461 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19462[]) * Int(_init_arg_19463[]))), Int(_init_arg_19463[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19462[]) + 1)), zeros(Bool, Int(_init_arg_19462[]) * Int(_init_arg_19463[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19462[])))
        _init_arg_19462 = glam_release!(_init_arg_19462, glam_args)
        _init_arg_19463 = glam_release!(_init_arg_19463, glam_args)
        __active_19374_in_dense_19464 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_19477 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_19478 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _active_19374, _changed_19388, _init_arg_19477, _init_arg_19478, D, G, ) = kernel_a90e767ef4fd4c1d838cefb0243e6b1d(_D_new_new_19387, __active_19374_alt_19461, _D_prev_19373, _active_19374, _changed_19388, D, G, __active_19374_in_dense_19464, _init_arg_19477, _init_arg_19478)
        __D_new_new_19387_alt_19476 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19477[]) * Int(_init_arg_19478[]))), Int(_init_arg_19478[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19477[]) + 1)), zeros(Bool, Int(_init_arg_19477[]) * Int(_init_arg_19478[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19477[])))
        _init_arg_19477 = glam_release!(_init_arg_19477, glam_args)
        _init_arg_19478 = glam_release!(_init_arg_19478, glam_args)
        __D_new_new_19387_in_dense_19479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _active_19374, _changed_19388, D, G, ) = kernel_891263652c2548349abf522ed4026209(__D_new_new_19387_alt_19476, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _active_19374, _changed_19388, D, G, __D_new_new_19387_in_dense_19479)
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
                (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_3d872abed5f84f95b1c488630ed38487(__active_19374_stored_19482, __active_19374_stored_19483, G, _G_stored_19484, _D_new_new_19387, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_prev_19373, _G_stored_19491, _active_19374, D, __D_new_new_19387_est_19485, __D_new_new_19387_use_dense_19481)
                __D_new_new_19387_est_19485 = glam_release!(__D_new_new_19387_est_19485, glam_args)
                __active_19374_stored_19482 = glam_release!(__active_19374_stored_19482, glam_args)
                __active_19374_stored_19483 = glam_release!(__active_19374_stored_19483, glam_args)
                if __D_new_new_19387_use_dense_19481[]
                    __D_new_new_19387_nnz_count_19480 = glam_release!(__D_new_new_19387_nnz_count_19480, glam_args)
                    _D_new_new_19387 = glam_release!(_D_new_new_19387, glam_args)
                    _D_new_new_19387 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_19374, 0), finch_size(G, 1), ))
                    __D_new_new_19387_nnz_count_19480 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_nnz_count_19480, ) = kernel_a2533703390549f989e197d96515b544(_active_19374, G, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, _D_new_new_19387, __D_new_new_19387_nnz_count_19480, finch_size(_active_19374, 0), finch_size(_active_19374, 1), finch_size(G, 1))
                    __D_new_new_19387_use_dense_19481 = glam_release!(__D_new_new_19387_use_dense_19481, glam_args)
                    __D_new_new_19387_stored_19486 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 0)
                    __D_new_new_19387_stored_19487 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 1)
                    __D_new_new_19387_use_dense_19481 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __D_new_new_19387_to_sparse_19488 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_to_sparse_19488, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_cb44dd19db9f484ab1a12042a6b631c5(__D_new_new_19387_stored_19486, __D_new_new_19387_stored_19487, _D_new_new_19387, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_use_dense_19481, __D_new_new_19387_to_sparse_19488)
                    __D_new_new_19387_stored_19486 = glam_release!(__D_new_new_19387_stored_19486, glam_args)
                    __D_new_new_19387_stored_19487 = glam_release!(__D_new_new_19387_stored_19487, glam_args)
                    if __D_new_new_19387_to_sparse_19488[]
                        __D_new_new_19387_to_sparse_19488 = glam_release!(__D_new_new_19387_to_sparse_19488, glam_args)
                        __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
                        __D_new_new_19387_alt_19476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1), ))
                        (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_4e60e979abde460696da19b0fedffcff(_D_new_new_19387, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_alt_19476, finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1))
                    else
                        __D_new_new_19387_to_sparse_19488 = glam_release!(__D_new_new_19387_to_sparse_19488, glam_args)
                    end
                else
                    __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
                    __D_new_new_19387_alt_19476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19374, 0), finch_size(G, 1), ))
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_d8732b97a16846fc93977e6cebfff65a(_active_19374, G, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, __D_new_new_19387_alt_19476, finch_size(_active_19374, 0), finch_size(_active_19374, 1), finch_size(G, 1))
                end
                __D_new_new_19387_in_dense_19479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_bdae27ae23c040aa96304ef308a7e341(__D_new_new_19387_use_dense_19481, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_in_dense_19479)
                __D_new_new_19387_use_dense_19481 = glam_release!(__D_new_new_19387_use_dense_19481, glam_args)
            else
                __active_19374_in_dense_19464 = glam_release!(__active_19374_in_dense_19464, glam_args)
                ___active_19374_alt_19461_stored_19490 = glam_dimension_size(__active_19374_alt_19461, 1)
                __D_new_new_19387_est_19492 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __D_new_new_19387_use_dense_19489 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_7ea0dcf7147f41a0be335fddbcb0f708(__active_19374_alt_19461, ___active_19374_alt_19461_stored_19490, G, _G_stored_19491, _D_new_new_19387, __D_new_new_19387_alt_19476, _D_prev_19373, _G_stored_19484, _active_19374, D, __D_new_new_19387_est_19492, __D_new_new_19387_use_dense_19489)
                ___active_19374_alt_19461_stored_19490 = glam_release!(___active_19374_alt_19461_stored_19490, glam_args)
                __D_new_new_19387_est_19492 = glam_release!(__D_new_new_19387_est_19492, glam_args)
                if __D_new_new_19387_use_dense_19489[]
                    __D_new_new_19387_nnz_count_19480 = glam_release!(__D_new_new_19387_nnz_count_19480, glam_args)
                    _D_new_new_19387 = glam_release!(_D_new_new_19387, glam_args)
                    _D_new_new_19387 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_19374_alt_19461, 0), finch_size(G, 1), ))
                    __D_new_new_19387_nnz_count_19480 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_nnz_count_19480, ) = kernel_b9a67840ad64413bb47a1f605937e743(__active_19374_alt_19461, G, __D_new_new_19387_alt_19476, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, _D_new_new_19387, __D_new_new_19387_nnz_count_19480, finch_size(__active_19374_alt_19461, 0), finch_size(__active_19374_alt_19461, 1), finch_size(G, 1))
                    __D_new_new_19387_use_dense_19489 = glam_release!(__D_new_new_19387_use_dense_19489, glam_args)
                    __D_new_new_19387_stored_19493 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 0)
                    __D_new_new_19387_stored_19494 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 1)
                    __D_new_new_19387_use_dense_19489 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __D_new_new_19387_to_sparse_19495 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_to_sparse_19495, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_cb44dd19db9f484ab1a12042a6b631c5(__D_new_new_19387_stored_19493, __D_new_new_19387_stored_19494, _D_new_new_19387, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_use_dense_19489, __D_new_new_19387_to_sparse_19495)
                    __D_new_new_19387_stored_19493 = glam_release!(__D_new_new_19387_stored_19493, glam_args)
                    __D_new_new_19387_stored_19494 = glam_release!(__D_new_new_19387_stored_19494, glam_args)
                    if __D_new_new_19387_to_sparse_19495[]
                        __D_new_new_19387_to_sparse_19495 = glam_release!(__D_new_new_19387_to_sparse_19495, glam_args)
                        __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
                        __D_new_new_19387_alt_19476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1), ))
                        (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_4e60e979abde460696da19b0fedffcff(_D_new_new_19387, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_alt_19476, finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1))
                    else
                        __D_new_new_19387_to_sparse_19495 = glam_release!(__D_new_new_19387_to_sparse_19495, glam_args)
                    end
                else
                    __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
                    __D_new_new_19387_alt_19476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19374_alt_19461, 0), finch_size(G, 1), ))
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_45aa973c3d984ccf9dc8cccbe5c0532d(__active_19374_alt_19461, G, __D_new_new_19387_use_dense_19489, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, __D_new_new_19387_alt_19476, finch_size(__active_19374_alt_19461, 0), finch_size(__active_19374_alt_19461, 1), finch_size(G, 1))
                end
                __D_new_new_19387_in_dense_19479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_bdae27ae23c040aa96304ef308a7e341(__D_new_new_19387_use_dense_19489, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_in_dense_19479)
                __D_new_new_19387_use_dense_19489 = glam_release!(__D_new_new_19387_use_dense_19489, glam_args)
            end
            if __D_new_new_19387_in_dense_19479[]
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_f0c070ffcf294b69840fa98a1919e6b2(D, _D_new_new_19387, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, G, finch_size(D, 0), finch_size(D, 1))
                _D_stored_19467 = glam_dimension_size(D, 0)
                _D_stored_19468 = glam_dimension_size(D, 1)
                __D_new_new_19387_stored_19469 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 0)
                __D_new_new_19387_stored_19470 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 1)
                __active_19374_est_19471 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __active_19374_use_dense_19466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_eb0c7e359a0a494798bbd2db0a218fcf(_D_stored_19467, _D_stored_19468, __D_new_new_19387_stored_19469, __D_new_new_19387_stored_19470, _active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_est_19471, __active_19374_use_dense_19466)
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
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __active_19374_nnz_count_19465, ) = kernel_b954add159ed471bb4a550eb26dcaf07(_D_new_new_19387, _D_prev_19373, D, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _G_stored_19484, _G_stored_19491, G, _active_19374, __active_19374_nnz_count_19465, finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1))
                    __active_19374_use_dense_19466 = glam_release!(__active_19374_use_dense_19466, glam_args)
                    __active_19374_stored_19472 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 0)
                    __active_19374_stored_19473 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 1)
                    __active_19374_use_dense_19466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_19374_to_sparse_19474 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_to_sparse_19474, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_8da28765a087437791b6375a23b46018(__active_19374_stored_19472, __active_19374_stored_19473, _active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_use_dense_19466, __active_19374_to_sparse_19474)
                    __active_19374_stored_19472 = glam_release!(__active_19374_stored_19472, glam_args)
                    __active_19374_stored_19473 = glam_release!(__active_19374_stored_19473, glam_args)
                    if __active_19374_to_sparse_19474[]
                        __active_19374_to_sparse_19474 = glam_release!(__active_19374_to_sparse_19474, glam_args)
                        __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
                        __active_19374_alt_19461 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19374, 0), finch_size(_active_19374, 1), ))
                        (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_aa74281b9f1c4ed5b30af113fd28a25a(_active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_alt_19461, finch_size(_active_19374, 0), finch_size(_active_19374, 1))
                    else
                        __active_19374_to_sparse_19474 = glam_release!(__active_19374_to_sparse_19474, glam_args)
                    end
                else
                    __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
                    __active_19374_alt_19461 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1), ))
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_4cb1848cf3fa44d7a9a2fbd49b1a0b50(_D_new_new_19387, _D_prev_19373, D, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_use_dense_19466, _G_stored_19484, _G_stored_19491, _active_19374, G, __active_19374_alt_19461, finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1))
                end
            else
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_86e098e3f2364d4a9efccf605c05395e(D, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, G, finch_size(D, 0), finch_size(D, 1))
                _D_stored_19467 = glam_dimension_size(D, 0)
                _D_stored_19468 = glam_dimension_size(D, 1)
                __D_new_new_19387_stored_19469 = glam_dimension_size(__D_new_new_19387_alt_19476, 0)
                __D_new_new_19387_stored_19470 = glam_dimension_size(__D_new_new_19387_alt_19476, 1)
                __active_19374_est_19471 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __active_19374_use_dense_19466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_eb0c7e359a0a494798bbd2db0a218fcf(_D_stored_19467, _D_stored_19468, __D_new_new_19387_stored_19469, __D_new_new_19387_stored_19470, _active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_est_19471, __active_19374_use_dense_19466)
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
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __active_19374_nnz_count_19465, ) = kernel_5524dc39845a4895b477604ec4bffd6e(__D_new_new_19387_alt_19476, _D_prev_19373, D, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _G_stored_19484, _G_stored_19491, G, _active_19374, __active_19374_nnz_count_19465, finch_size(__D_new_new_19387_alt_19476, 0), finch_size(__D_new_new_19387_alt_19476, 1))
                    __active_19374_use_dense_19466 = glam_release!(__active_19374_use_dense_19466, glam_args)
                    __active_19374_stored_19472 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 0)
                    __active_19374_stored_19473 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 1)
                    __active_19374_use_dense_19466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_19374_to_sparse_19474 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_to_sparse_19474, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_8da28765a087437791b6375a23b46018(__active_19374_stored_19472, __active_19374_stored_19473, _active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_use_dense_19466, __active_19374_to_sparse_19474)
                    __active_19374_stored_19472 = glam_release!(__active_19374_stored_19472, glam_args)
                    __active_19374_stored_19473 = glam_release!(__active_19374_stored_19473, glam_args)
                    if __active_19374_to_sparse_19474[]
                        __active_19374_to_sparse_19474 = glam_release!(__active_19374_to_sparse_19474, glam_args)
                        __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
                        __active_19374_alt_19461 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19374, 0), finch_size(_active_19374, 1), ))
                        (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_aa74281b9f1c4ed5b30af113fd28a25a(_active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_alt_19461, finch_size(_active_19374, 0), finch_size(_active_19374, 1))
                    else
                        __active_19374_to_sparse_19474 = glam_release!(__active_19374_to_sparse_19474, glam_args)
                    end
                else
                    __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
                    __active_19374_alt_19461 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_19387_alt_19476, 0), finch_size(__D_new_new_19387_alt_19476, 1), ))
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_59ebf59a356e4f25b3f575934df8af4d(__D_new_new_19387_alt_19476, _D_prev_19373, D, __D_new_new_19387_in_dense_19479, __active_19374_use_dense_19466, _D_new_new_19387, _G_stored_19484, _G_stored_19491, _active_19374, G, __active_19374_alt_19461, finch_size(__D_new_new_19387_alt_19476, 0), finch_size(__D_new_new_19387_alt_19476, 1))
                end
            end
            __active_19374_in_dense_19464 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_477af50228404ab7aaf60f36fc007d12(__active_19374_use_dense_19466, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __active_19374_in_dense_19464)
            if __active_19374_use_dense_19466[]
                __active_19374_use_dense_19466 = glam_release!(__active_19374_use_dense_19466, glam_args)
                _changed_19388 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, _changed_19388, D, G, ) = kernel_ae4921674916469fa0459c486852b8fa(_active_19374, D, _D_prev_19373, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _G_stored_19484, _G_stored_19491, G, _changed_19388, finch_size(_active_19374, 0), finch_size(_active_19374, 1))
            else
                __active_19374_use_dense_19466 = glam_release!(__active_19374_use_dense_19466, glam_args)
                _changed_19388 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, _changed_19388, D, G, ) = kernel_927000c02c34407c9c7ca4566f93fab2(__active_19374_alt_19461, D, _D_prev_19373, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_in_dense_19464, _D_new_new_19387, _G_stored_19484, _G_stored_19491, _active_19374, G, _changed_19388, finch_size(__active_19374_alt_19461, 0), finch_size(__active_19374_alt_19461, 1))
            end
        end
        _changed_19388 = glam_release!(_changed_19388, glam_args)
        __active_19374_in_alt_19475 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__D_new_new_19387_in_dense_19479, __active_19374_in_alt_19475, D, ) = kernel_e2dd1612dea145529a09bf258e5db0d8(__active_19374_in_dense_19464, __D_new_new_19387_in_dense_19479, D, __active_19374_in_alt_19475)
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
        (__D_new_new_19387_in_alt_19496, D, ) = kernel_7cc3c6c1233d417fa28be3776e330c7c(__D_new_new_19387_in_dense_19479, D, __D_new_new_19387_in_alt_19496)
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
