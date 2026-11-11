module Glam_multi_source_bfs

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #init_arg#8181 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8182 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8181, #init_arg#8182, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9f4080b5983a4740b33589766add8b80_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_9f4080b5983a4740b33589766add8b80(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_9f4080b5983a4740b33589766add8b80_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #init_arg#8183 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8184 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8183, #init_arg#8184, G, S, level
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_18a304fc37bd42bc92c6bdeb8d58f11a_scalars(v0,v1,v2,v3,v4)
        v3[] := finch_size(v0,0)
        v4[] := finch_size(v1,0)
        return v3,v4,v1,v0,v2
    end
end)

function kernel_18a304fc37bd42bc92c6bdeb8d58f11a(v0, v1, v2, v3, v4)
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_results = kernel_18a304fc37bd42bc92c6bdeb8d58f11a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 2
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8185 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8186 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#8185, #init_arg#8186, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_6def8e184f3f44d7932ea4eddcd8fe3a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v4 .= false
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v0[v20,v19]
                    if !isequal(v21,false)
                        v4[v20,v19] <<Finch.initwrite(false)>>= v21
                    end
                end
            end
        end
        for v22 = 1:v11
            for v23 = 1:v12
                v1[v23,v22] := true
            end
        end
        v5[] := 1
        v6[] := true
        v7[] := finch_size(v4,0)
        v8[] := finch_size(v4,1)
        return v7,v8,v2,v4,v3,v5,v6,v1
    end
end)

function kernel_6def8e184f3f44d7932ea4eddcd8fe3a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_6def8e184f3f44d7932ea4eddcd8fe3a_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#8192 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8193 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#8178, #init_arg#8192, #init_arg#8193, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9c6241fc7c3848e995954afc31a9b3b2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := finch_size(v0,0)
        v8[] := finch_size(v0,1)
        return v1,v7,v8,v2,v0,v3,v4,v5,v6
    end
end)

function kernel_9c6241fc7c3848e995954afc31a9b3b2(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_9c6241fc7c3848e995954afc31a9b3b2_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 4
# arguments: #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8194 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#8204 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#8205 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #frontier#8178, #frontier_alt#8191, #frontier_in_dense#8194, #init_arg#8204, #init_arg#8205, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_b60fc7b037a94f8c8d70ec712a4085f6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := false
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v0,v1,v8,v9,v10,v2,v3,v4,v5,v6,v7
    end
end)

function kernel_b60fc7b037a94f8c8d70ec712a4085f6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_b60fc7b037a94f8c8d70ec712a4085f6_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 5
# arguments: ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8194 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #frontier#8178, #frontier_alt#8191, #frontier_in_dense#8194, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_723fffe89ee047dba3e614fa5b4c2457_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_723fffe89ee047dba3e614fa5b4c2457(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_723fffe89ee047dba3e614fa5b4c2457_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 6
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_est#8210 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_use_dense#8208 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_use_dense#8208, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_775322ce1574454e96c50653d89916d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v1[v27,v26]
                    v0[v27,v26] |= (v28 * v2[])
                    v3[v27,v26] &= !(v28)
                end
            end
        end
        v10[] := min(((max(min(finch_size(v1,0),finch_size(v3,0)),1) * max(min(finch_size(v1,1),finch_size(v4,0)),1)) * max(min(v5[],finch_size(v3,1)),1)),(finch_size(v6,0) * finch_size(v6,1)))
        v11[] := (v10[] > (0.04 * (finch_size(v6,0) * finch_size(v6,1))))
        return v6,v11,v5,v7,v8,v1,v4,v9,v0,v2,v3
    end
end)

function kernel_775322ce1574454e96c50653d89916d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_775322ce1574454e96c50653d89916d9_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#8178_alt#8203_nnz_count#8207 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8178_alt#8203, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited, ###frontier#8178_alt#8203_nnz_count#8207
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_d2de0df35c5e4c9998097be6a8146689_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v9 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,false)
                        for v28 = 1:v14
                            v9[v28,v25] |= Finch.and(Finch.and(v27,v1[v28,v26]),v2[v28,v25])
                        end
                    end
                end
            end
        end
        v10 .= 0
        for v29 = 1:v11
            for v30 = 1:v14
                v10[] += !isequal(v9[v30,v29],false)
            end
        end
        return v9,v3,v4,v5,v0,v1,v6,v7,v8,v2,v10
    end
end)

function kernel_d2de0df35c5e4c9998097be6a8146689(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_d2de0df35c5e4c9998097be6a8146689_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 8
# arguments: ###frontier#8178_alt#8203_stored#8211 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8178_alt#8203_stored#8212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_use_dense#8208 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8178_to_sparse#8213 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_to_sparse#8213, ##frontier#8178_use_dense#8208, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7eae3664bcbb49fc859d2d176b3604ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v13,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_7eae3664bcbb49fc859d2d176b3604ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_7eae3664bcbb49fc859d2d176b3604ac_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9, glam_s_v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_use_dense#8208 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_use_dense#8208, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_985e2f0bfa844cc29b8c3cb8c0928a47_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,false)
                        v10[v26,v25] <<Finch.initwrite(false)>>= v27
                    end
                end
            end
        end
        return v0,v1,v2,v3,v10,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_985e2f0bfa844cc29b8c3cb8c0928a47(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_985e2f0bfa844cc29b8c3cb8c0928a47_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 10
# arguments: #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_use_dense#8208 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_use_dense#8208, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_c9521c43923847feadf4de902fda5615_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,false)
                        for v28 = 1:v14
                            let v29 = v2[v28,v25]
                                let v30 = v1[v28,v26]
                                    if !isequal(Finch.and(Finch.and(v27,v30),v29),false)
                                        v10[v28,v25] |= Finch.and(Finch.and(v27,v30),v29)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v10,v0,v1,v7,v8,v9,v2
    end
end)

function kernel_c9521c43923847feadf4de902fda5615(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v14)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_c9521c43923847feadf4de902fda5615_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v14)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 11
# arguments: ##frontier#8178_use_dense#8208 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_725f0b8e54334943a5bbb43a90413c33_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_725f0b8e54334943a5bbb43a90413c33(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_725f0b8e54334943a5bbb43a90413c33_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_d0cdbd95b9e7450f93d5fc7801f35929_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v1[v25,v24]
                    v0[v25,v24] |= (v26 * v2[])
                    v3[v25,v24] &= !(v26)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v1,v0,v2,v3
    end
end)

function kernel_d0cdbd95b9e7450f93d5fc7801f35929(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_d0cdbd95b9e7450f93d5fc7801f35929_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 13
# arguments: #frontier_stored#8215 :: FiberTensorFType(ElementLevelFType(fv=0.0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_stored#8216 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8178_est#8218 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_use_dense#8214 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_use_dense#8214, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a3a3e47c684f4346b3bb5804758efca1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(((max(min(v0[],finch_size(v1,0)),1) * max(min(v2[],finch_size(v3,0)),1)) * max(min(v4[],finch_size(v1,1)),1)),(finch_size(v5,0) * finch_size(v5,1)))
        v13[] := (v12[] > (0.04 * (finch_size(v5,0) * finch_size(v5,1))))
        return v5,v13,v6,v4,v7,v8,v3,v9,v10,v11,v1
    end
end)

function kernel_a3a3e47c684f4346b3bb5804758efca1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_a3a3e47c684f4346b3bb5804758efca1_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 14
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#8178_alt#8203_nnz_count#8207 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8178_alt#8203, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited, ###frontier#8178_alt#8203_nnz_count#8207
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_8d84a7f8435c4554ac262c82843a7319_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v9 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,false)
                        for v28 = 1:v14
                            v9[v28,v25] |= Finch.and(Finch.and(v27,v1[v28,v26]),v2[v28,v25])
                        end
                    end
                end
            end
        end
        v10 .= 0
        for v29 = 1:v11
            for v30 = 1:v14
                v10[] += !isequal(v9[v30,v29],false)
            end
        end
        return v9,v3,v4,v5,v6,v1,v0,v7,v8,v2,v10
    end
end)

function kernel_8d84a7f8435c4554ac262c82843a7319(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_8d84a7f8435c4554ac262c82843a7319_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 15
# arguments: ###frontier#8178_alt#8203_stored#8219 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8178_alt#8203_stored#8220 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_use_dense#8214 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8178_to_sparse#8221 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_to_sparse#8221, ##frontier#8178_use_dense#8214, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
# reuses kernel_7eae3664bcbb49fc859d2d176b3604ac

# block kernel 16
# arguments: ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_use_dense#8214 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_use_dense#8214, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
# reuses kernel_985e2f0bfa844cc29b8c3cb8c0928a47

# block kernel 17
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_use_dense#8214 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_use_dense#8214, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_0fb85a12998a4db3868b393da655993c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v10 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,false)
                        for v28 = 1:v14
                            let v29 = v2[v28,v25]
                                let v30 = v1[v28,v26]
                                    if !isequal(Finch.and(Finch.and(v27,v30),v29),false)
                                        v10[v28,v25] |= Finch.and(Finch.and(v27,v30),v29)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v10,v7,v1,v0,v8,v9,v2
    end
end)

function kernel_0fb85a12998a4db3868b393da655993c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v14)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0fb85a12998a4db3868b393da655993c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v14)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 18
# arguments: ##frontier#8178_use_dense#8214 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited
# reuses kernel_725f0b8e54334943a5bbb43a90413c33

# block kernel 19
# arguments: ##frontier#8178_stored#8197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_stored#8198 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#8199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_88230fc7757746369dc42e3255abf4bc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min((max(v0[],1) * max(v1[],1)),(finch_size(v2,0) * finch_size(v2,1)))
        v14[] := (v13[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v2,v14,v8,v9,v10,v11,v12
    end
end)

function kernel_88230fc7757746369dc42e3255abf4bc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_88230fc7757746369dc42e3255abf4bc_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#8191_nnz_count#8195 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited, ##frontier_alt#8191_nnz_count#8195
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_c5fc70f7e3304746a740cc70d4fcd0ed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= false
        v11 .= 0
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    v10[v27,v26] <<Finch.initwrite(false)>>= v28
                    v11[] += !isequal(v28,false)
                end
            end
        end
        return v0,v1,v2,v3,v4,v10,v5,v6,v7,v8,v9,v11
    end
end)

function kernel_c5fc70f7e3304746a740cc70d4fcd0ed(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_c5fc70f7e3304746a740cc70d4fcd0ed_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 21
# arguments: ##frontier_alt#8191_stored#8200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8191_stored#8201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8202 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_to_sparse#8202, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_261f9859f38d42fc873b49483fc91e7a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v3,v4,v5,v6,v7,v2,v14,v13,v8,v9,v10,v11,v12
    end
end)

function kernel_261f9859f38d42fc873b49483fc91e7a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_261f9859f38d42fc873b49483fc91e7a_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_37d5cee1bb2142a9b06cc5698cae56b7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,false)
                        v11[v27,v26] <<Finch.initwrite(false)>>= v28
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v11,v8,v9,v10
    end
end)

function kernel_37d5cee1bb2142a9b06cc5698cae56b7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_37d5cee1bb2142a9b06cc5698cae56b7_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 23
# arguments: ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
# reuses kernel_37d5cee1bb2142a9b06cc5698cae56b7

# block kernel 24
# arguments: ##frontier#8178_stored#8197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_stored#8198 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#8199 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
# reuses kernel_88230fc7757746369dc42e3255abf4bc

# block kernel 25
# arguments: #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#8191_nnz_count#8195 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, G, frontier, level, level_idx, unvisited, ##frontier_alt#8191_nnz_count#8195
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_d21436d272cc4f85bdd27b878ac4f5fa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= false
        v11 .= 0
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    v10[v27,v26] <<Finch.initwrite(false)>>= v28
                    v11[] += !isequal(v28,false)
                end
            end
        end
        return v1,v2,v3,v4,v0,v10,v5,v6,v7,v8,v9,v11
    end
end)

function kernel_d21436d272cc4f85bdd27b878ac4f5fa(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_d21436d272cc4f85bdd27b878ac4f5fa_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 26
# arguments: ##frontier_alt#8191_stored#8200 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8191_stored#8201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8202 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_to_sparse#8202, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
# reuses kernel_261f9859f38d42fc873b49483fc91e7a

# block kernel 27
# arguments: #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4fed15e7a7f1406bb7c2b220e2ceab80_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,false)
                        v11[v27,v26] <<Finch.initwrite(false)>>= v28
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v11,v8,v9,v10
    end
end)

function kernel_4fed15e7a7f1406bb7c2b220e2ceab80(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_4fed15e7a7f1406bb7c2b220e2ceab80_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 28
# arguments: #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_75790eb0760648ea9a6b6911feece4b3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,false)
                        v11[v27,v26] <<Finch.initwrite(false)>>= v28
                    end
                end
            end
        end
        return v1,v2,v3,v4,v0,v5,v6,v7,v11,v8,v9,v10
    end
end)

function kernel_75790eb0760648ea9a6b6911feece4b3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_75790eb0760648ea9a6b6911feece4b3_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 29
# arguments: #frontier_use_dense#8196 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8194 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_in_dense#8194, #frontier_use_dense#8196, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d315f56da4f14f5aa7b7b7489edfbe6d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v12,v0,v8,v9,v10,v1,v11
    end
end)

function kernel_d315f56da4f14f5aa7b7b7489edfbe6d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_d315f56da4f14f5aa7b7b7489edfbe6d_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: ##frontier_alt#8191_stored#8223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8194 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_in_dense#8194, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e16a838796b14531b84b06992476d0a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13,v12
    end
end)

function kernel_e16a838796b14531b84b06992476d0a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_e16a838796b14531b84b06992476d0a3_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 31
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_alt#8203 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8178_in_dense#8206 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8209 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8217 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8178 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8191 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8194 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8178_alt#8203, ##frontier#8178_in_dense#8206, #G_stored#8209, #G_stored#8217, #frontier#8178, #frontier_alt#8191, #frontier_in_dense#8194, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_6ff1aca3f87444589c777c2d52190f17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                v12[] |= v0[v28,v27]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

function kernel_6ff1aca3f87444589c777c2d52190f17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_6ff1aca3f87444589c777c2d52190f17_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_bfs(G, S)
    local _init_arg_8181, _init_arg_8182, level, _init_arg_8183, _init_arg_8184, unvisited, frontier, level_idx, nonempty, _init_arg_8185, _init_arg_8186, _frontier_8178, _init_arg_8192, _init_arg_8193, _frontier_alt_8191, __frontier_alt_8191_nnz_count_8195, _frontier_in_dense_8194, _init_arg_8204, _init_arg_8205, __frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, __frontier_8178_est_8210, __frontier_8178_use_dense_8208, ___frontier_8178_alt_8203_stored_8211, ___frontier_8178_alt_8203_stored_8212, __frontier_8178_to_sparse_8213, _frontier_stored_8215, _frontier_stored_8216, __frontier_8178_est_8218, __frontier_8178_use_dense_8214, ___frontier_8178_alt_8203_stored_8219, ___frontier_8178_alt_8203_stored_8220, __frontier_8178_to_sparse_8221, __frontier_8178_stored_8197, __frontier_8178_stored_8198, _frontier_est_8199, _frontier_use_dense_8196, __frontier_alt_8191_stored_8200, __frontier_alt_8191_stored_8201, _frontier_to_sparse_8202, __frontier_alt_8191_stored_8223
    glam_args = (G, S, )
    _init_arg_8181 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8182 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8181, _init_arg_8182, G, S, ) = kernel_9f4080b5983a4740b33589766add8b80(S, G, _init_arg_8181, _init_arg_8182)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(_init_arg_8181[]) * Int(_init_arg_8182[]))), Int(_init_arg_8182[])), Int(_init_arg_8181[])))
    _init_arg_8181 = glam_release!(_init_arg_8181, glam_args)
    _init_arg_8182 = glam_release!(_init_arg_8182, glam_args)
    _init_arg_8183 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8184 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8183, _init_arg_8184, G, S, level, ) = kernel_18a304fc37bd42bc92c6bdeb8d58f11a(S, G, level, _init_arg_8183, _init_arg_8184)
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8183[]) * Int(_init_arg_8184[]))), Int(_init_arg_8184[])), Int(_init_arg_8183[])))
    _init_arg_8183 = glam_release!(_init_arg_8183, glam_args)
    _init_arg_8184 = glam_release!(_init_arg_8184, glam_args)
    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8185 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8186 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_8185, _init_arg_8186, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_6def8e184f3f44d7932ea4eddcd8fe3a(S, unvisited, G, level, frontier, level_idx, nonempty, _init_arg_8185, _init_arg_8186, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _frontier_8178 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8185[]) * Int(_init_arg_8186[]))), Int(_init_arg_8186[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8185[]) + 1)), zeros(Bool, Int(_init_arg_8185[]) * Int(_init_arg_8186[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8185[])))
    _init_arg_8185 = glam_release!(_init_arg_8185, glam_args)
    _init_arg_8186 = glam_release!(_init_arg_8186, glam_args)
    _init_arg_8192 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8193 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8178, _init_arg_8192, _init_arg_8193, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_9c6241fc7c3848e995954afc31a9b3b2(frontier, _frontier_8178, G, level, level_idx, nonempty, unvisited, _init_arg_8192, _init_arg_8193)
    _frontier_alt_8191 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8192[]) * Int(_init_arg_8193[]))), Int(_init_arg_8193[])), Int(_init_arg_8192[])))
    _init_arg_8192 = glam_release!(_init_arg_8192, glam_args)
    _init_arg_8193 = glam_release!(_init_arg_8193, glam_args)
    __frontier_alt_8191_nnz_count_8195 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_8194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_8204 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_8205 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_frontier_8178, _frontier_alt_8191, _frontier_in_dense_8194, _init_arg_8204, _init_arg_8205, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_b60fc7b037a94f8c8d70ec712a4085f6(_frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_8194, _init_arg_8204, _init_arg_8205)
    __frontier_8178_alt_8203 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8204[]) * Int(_init_arg_8205[]))), Int(_init_arg_8205[])), Int(_init_arg_8204[])))
    _init_arg_8204 = glam_release!(_init_arg_8204, glam_args)
    _init_arg_8205 = glam_release!(_init_arg_8205, glam_args)
    ___frontier_8178_alt_8203_nnz_count_8207 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_8178_in_dense_8206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _frontier_8178, _frontier_alt_8191, _frontier_in_dense_8194, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_723fffe89ee047dba3e614fa5b4c2457(__frontier_8178_alt_8203, _frontier_8178, _frontier_alt_8191, _frontier_in_dense_8194, G, frontier, level, level_idx, nonempty, unvisited, __frontier_8178_in_dense_8206)
    _G_stored_8209 = glam_dimension_size(G, 1)
    _G_stored_8217 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_8178_in_dense_8206 = glam_release!(__frontier_8178_in_dense_8206, glam_args)
        if _frontier_in_dense_8194[]
            _frontier_in_dense_8194 = glam_release!(_frontier_in_dense_8194, glam_args)
            __frontier_8178_est_8210 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_8178_use_dense_8208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8178_alt_8203, __frontier_8178_use_dense_8208, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_775322ce1574454e96c50653d89916d9(level, _frontier_alt_8191, level_idx, unvisited, G, _G_stored_8209, __frontier_8178_alt_8203, _G_stored_8217, _frontier_8178, frontier, __frontier_8178_est_8210, __frontier_8178_use_dense_8208, finch_size(level, 0), finch_size(level, 1))
            __frontier_8178_est_8210 = glam_release!(__frontier_8178_est_8210, glam_args)
            if __frontier_8178_use_dense_8208[]
                ___frontier_8178_alt_8203_nnz_count_8207 = glam_release!(___frontier_8178_alt_8203_nnz_count_8207, glam_args)
                __frontier_8178_alt_8203 = glam_release!(__frontier_8178_alt_8203, glam_args)
                __frontier_8178_alt_8203 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_8191, 0), finch_size(G, 1), ))
                ___frontier_8178_alt_8203_nnz_count_8207 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_8178_alt_8203, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ___frontier_8178_alt_8203_nnz_count_8207, ) = kernel_d2de0df35c5e4c9998097be6a8146689(_frontier_alt_8191, G, unvisited, _G_stored_8209, _G_stored_8217, _frontier_8178, frontier, level, level_idx, __frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, finch_size(_frontier_alt_8191, 0), finch_size(_frontier_alt_8191, 1), finch_size(G, 1))
                __frontier_8178_use_dense_8208 = glam_release!(__frontier_8178_use_dense_8208, glam_args)
                ___frontier_8178_alt_8203_stored_8211 = glam_nnz(__frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, 0)
                ___frontier_8178_alt_8203_stored_8212 = glam_nnz(__frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, 1)
                __frontier_8178_use_dense_8208 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_8178_to_sparse_8213 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8178_alt_8203, __frontier_8178_to_sparse_8213, __frontier_8178_use_dense_8208, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_7eae3664bcbb49fc859d2d176b3604ac(___frontier_8178_alt_8203_stored_8211, ___frontier_8178_alt_8203_stored_8212, __frontier_8178_alt_8203, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, __frontier_8178_use_dense_8208, __frontier_8178_to_sparse_8213)
                ___frontier_8178_alt_8203_stored_8211 = glam_release!(___frontier_8178_alt_8203_stored_8211, glam_args)
                ___frontier_8178_alt_8203_stored_8212 = glam_release!(___frontier_8178_alt_8203_stored_8212, glam_args)
                if __frontier_8178_to_sparse_8213[]
                    __frontier_8178_to_sparse_8213 = glam_release!(__frontier_8178_to_sparse_8213, glam_args)
                    _frontier_8178 = glam_release!(_frontier_8178, glam_args)
                    _frontier_8178 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1), ))
                    (__frontier_8178_alt_8203, __frontier_8178_use_dense_8208, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_985e2f0bfa844cc29b8c3cb8c0928a47(__frontier_8178_alt_8203, __frontier_8178_use_dense_8208, _G_stored_8209, _G_stored_8217, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, _frontier_8178, finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1))
                else
                    __frontier_8178_to_sparse_8213 = glam_release!(__frontier_8178_to_sparse_8213, glam_args)
                end
            else
                _frontier_8178 = glam_release!(_frontier_8178, glam_args)
                _frontier_8178 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8191, 0), finch_size(G, 1), ))
                (__frontier_8178_alt_8203, __frontier_8178_use_dense_8208, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_c9521c43923847feadf4de902fda5615(_frontier_alt_8191, G, unvisited, __frontier_8178_alt_8203, __frontier_8178_use_dense_8208, _G_stored_8209, _G_stored_8217, frontier, level, level_idx, _frontier_8178, finch_size(_frontier_alt_8191, 0), finch_size(_frontier_alt_8191, 1), finch_size(G, 1))
            end
            __frontier_8178_in_dense_8206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_725f0b8e54334943a5bbb43a90413c33(__frontier_8178_use_dense_8208, __frontier_8178_alt_8203, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, __frontier_8178_in_dense_8206)
            __frontier_8178_use_dense_8208 = glam_release!(__frontier_8178_use_dense_8208, glam_args)
        else
            _frontier_in_dense_8194 = glam_release!(_frontier_in_dense_8194, glam_args)
            (__frontier_8178_alt_8203, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_d0cdbd95b9e7450f93d5fc7801f35929(level, frontier, level_idx, unvisited, __frontier_8178_alt_8203, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, finch_size(level, 0), finch_size(level, 1))
            _frontier_stored_8215 = glam_dimension_size(frontier, 0)
            _frontier_stored_8216 = glam_dimension_size(frontier, 1)
            __frontier_8178_est_8218 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_8178_use_dense_8214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8178_alt_8203, __frontier_8178_use_dense_8214, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_a3a3e47c684f4346b3bb5804758efca1(_frontier_stored_8215, unvisited, _frontier_stored_8216, G, _G_stored_8217, __frontier_8178_alt_8203, _G_stored_8209, _frontier_8178, _frontier_alt_8191, frontier, level, level_idx, __frontier_8178_est_8218, __frontier_8178_use_dense_8214)
            __frontier_8178_est_8218 = glam_release!(__frontier_8178_est_8218, glam_args)
            _frontier_stored_8215 = glam_release!(_frontier_stored_8215, glam_args)
            _frontier_stored_8216 = glam_release!(_frontier_stored_8216, glam_args)
            if __frontier_8178_use_dense_8214[]
                ___frontier_8178_alt_8203_nnz_count_8207 = glam_release!(___frontier_8178_alt_8203_nnz_count_8207, glam_args)
                __frontier_8178_alt_8203 = glam_release!(__frontier_8178_alt_8203, glam_args)
                __frontier_8178_alt_8203 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                ___frontier_8178_alt_8203_nnz_count_8207 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_8178_alt_8203, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ___frontier_8178_alt_8203_nnz_count_8207, ) = kernel_8d84a7f8435c4554ac262c82843a7319(frontier, G, unvisited, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, level, level_idx, __frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                __frontier_8178_use_dense_8214 = glam_release!(__frontier_8178_use_dense_8214, glam_args)
                ___frontier_8178_alt_8203_stored_8219 = glam_nnz(__frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, 0)
                ___frontier_8178_alt_8203_stored_8220 = glam_nnz(__frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, 1)
                __frontier_8178_use_dense_8214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_8178_to_sparse_8221 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8178_alt_8203, __frontier_8178_to_sparse_8221, __frontier_8178_use_dense_8214, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_7eae3664bcbb49fc859d2d176b3604ac(___frontier_8178_alt_8203_stored_8219, ___frontier_8178_alt_8203_stored_8220, __frontier_8178_alt_8203, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, __frontier_8178_use_dense_8214, __frontier_8178_to_sparse_8221)
                ___frontier_8178_alt_8203_stored_8219 = glam_release!(___frontier_8178_alt_8203_stored_8219, glam_args)
                ___frontier_8178_alt_8203_stored_8220 = glam_release!(___frontier_8178_alt_8203_stored_8220, glam_args)
                if __frontier_8178_to_sparse_8221[]
                    __frontier_8178_to_sparse_8221 = glam_release!(__frontier_8178_to_sparse_8221, glam_args)
                    _frontier_8178 = glam_release!(_frontier_8178, glam_args)
                    _frontier_8178 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1), ))
                    (__frontier_8178_alt_8203, __frontier_8178_use_dense_8214, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_985e2f0bfa844cc29b8c3cb8c0928a47(__frontier_8178_alt_8203, __frontier_8178_use_dense_8214, _G_stored_8209, _G_stored_8217, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, _frontier_8178, finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1))
                else
                    __frontier_8178_to_sparse_8221 = glam_release!(__frontier_8178_to_sparse_8221, glam_args)
                end
            else
                _frontier_8178 = glam_release!(_frontier_8178, glam_args)
                _frontier_8178 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(frontier, 0), finch_size(G, 1), ))
                (__frontier_8178_alt_8203, __frontier_8178_use_dense_8214, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_0fb85a12998a4db3868b393da655993c(frontier, G, unvisited, __frontier_8178_alt_8203, __frontier_8178_use_dense_8214, _G_stored_8209, _G_stored_8217, _frontier_alt_8191, level, level_idx, _frontier_8178, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
            end
            __frontier_8178_in_dense_8206 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, ) = kernel_725f0b8e54334943a5bbb43a90413c33(__frontier_8178_use_dense_8214, __frontier_8178_alt_8203, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, __frontier_8178_in_dense_8206)
            __frontier_8178_use_dense_8214 = glam_release!(__frontier_8178_use_dense_8214, glam_args)
        end
        if __frontier_8178_in_dense_8206[]
            __frontier_8178_stored_8197 = glam_nnz(__frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, 0)
            __frontier_8178_stored_8198 = glam_nnz(__frontier_8178_alt_8203, ___frontier_8178_alt_8203_nnz_count_8207, 1)
            _frontier_est_8199 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_8196 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_88230fc7757746369dc42e3255abf4bc(__frontier_8178_stored_8197, __frontier_8178_stored_8198, _frontier_alt_8191, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, G, frontier, level, level_idx, unvisited, _frontier_est_8199, _frontier_use_dense_8196)
            __frontier_8178_stored_8197 = glam_release!(__frontier_8178_stored_8197, glam_args)
            __frontier_8178_stored_8198 = glam_release!(__frontier_8178_stored_8198, glam_args)
            _frontier_est_8199 = glam_release!(_frontier_est_8199, glam_args)
            if _frontier_use_dense_8196[]
                __frontier_alt_8191_nnz_count_8195 = glam_release!(__frontier_alt_8191_nnz_count_8195, glam_args)
                _frontier_alt_8191 = glam_release!(_frontier_alt_8191, glam_args)
                _frontier_alt_8191 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1), ))
                __frontier_alt_8191_nnz_count_8195 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, __frontier_alt_8191_nnz_count_8195, ) = kernel_c5fc70f7e3304746a740cc70d4fcd0ed(__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, G, frontier, level, level_idx, unvisited, _frontier_alt_8191, __frontier_alt_8191_nnz_count_8195, finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1))
                _frontier_use_dense_8196 = glam_release!(_frontier_use_dense_8196, glam_args)
                __frontier_alt_8191_stored_8200 = glam_nnz(_frontier_alt_8191, __frontier_alt_8191_nnz_count_8195, 0)
                __frontier_alt_8191_stored_8201 = glam_nnz(_frontier_alt_8191, __frontier_alt_8191_nnz_count_8195, 1)
                _frontier_use_dense_8196 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_8202 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_to_sparse_8202, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_261f9859f38d42fc873b49483fc91e7a(__frontier_alt_8191_stored_8200, __frontier_alt_8191_stored_8201, _frontier_alt_8191, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, G, frontier, level, level_idx, unvisited, _frontier_use_dense_8196, _frontier_to_sparse_8202)
                __frontier_alt_8191_stored_8200 = glam_release!(__frontier_alt_8191_stored_8200, glam_args)
                __frontier_alt_8191_stored_8201 = glam_release!(__frontier_alt_8191_stored_8201, glam_args)
                if _frontier_to_sparse_8202[]
                    _frontier_to_sparse_8202 = glam_release!(_frontier_to_sparse_8202, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1), ))
                    (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_37d5cee1bb2142a9b06cc5698cae56b7(__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_use_dense_8196, G, level, level_idx, unvisited, frontier, finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1))
                else
                    _frontier_to_sparse_8202 = glam_release!(_frontier_to_sparse_8202, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1), ))
                (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_37d5cee1bb2142a9b06cc5698cae56b7(__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_use_dense_8196, G, level, level_idx, unvisited, frontier, finch_size(__frontier_8178_alt_8203, 0), finch_size(__frontier_8178_alt_8203, 1))
            end
        else
            __frontier_8178_stored_8197 = glam_dimension_size(_frontier_8178, 0)
            __frontier_8178_stored_8198 = glam_dimension_size(_frontier_8178, 1)
            _frontier_est_8199 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_8196 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_88230fc7757746369dc42e3255abf4bc(__frontier_8178_stored_8197, __frontier_8178_stored_8198, _frontier_alt_8191, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, G, frontier, level, level_idx, unvisited, _frontier_est_8199, _frontier_use_dense_8196)
            __frontier_8178_stored_8197 = glam_release!(__frontier_8178_stored_8197, glam_args)
            __frontier_8178_stored_8198 = glam_release!(__frontier_8178_stored_8198, glam_args)
            _frontier_est_8199 = glam_release!(_frontier_est_8199, glam_args)
            if _frontier_use_dense_8196[]
                __frontier_alt_8191_nnz_count_8195 = glam_release!(__frontier_alt_8191_nnz_count_8195, glam_args)
                _frontier_alt_8191 = glam_release!(_frontier_alt_8191, glam_args)
                _frontier_alt_8191 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_8178, 0), finch_size(_frontier_8178, 1), ))
                __frontier_alt_8191_nnz_count_8195 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, level_idx, unvisited, __frontier_alt_8191_nnz_count_8195, ) = kernel_d21436d272cc4f85bdd27b878ac4f5fa(_frontier_8178, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, G, frontier, level, level_idx, unvisited, _frontier_alt_8191, __frontier_alt_8191_nnz_count_8195, finch_size(_frontier_8178, 0), finch_size(_frontier_8178, 1))
                _frontier_use_dense_8196 = glam_release!(_frontier_use_dense_8196, glam_args)
                __frontier_alt_8191_stored_8200 = glam_nnz(_frontier_alt_8191, __frontier_alt_8191_nnz_count_8195, 0)
                __frontier_alt_8191_stored_8201 = glam_nnz(_frontier_alt_8191, __frontier_alt_8191_nnz_count_8195, 1)
                _frontier_use_dense_8196 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_8202 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_to_sparse_8202, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_261f9859f38d42fc873b49483fc91e7a(__frontier_alt_8191_stored_8200, __frontier_alt_8191_stored_8201, _frontier_alt_8191, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, G, frontier, level, level_idx, unvisited, _frontier_use_dense_8196, _frontier_to_sparse_8202)
                __frontier_alt_8191_stored_8200 = glam_release!(__frontier_alt_8191_stored_8200, glam_args)
                __frontier_alt_8191_stored_8201 = glam_release!(__frontier_alt_8191_stored_8201, glam_args)
                if _frontier_to_sparse_8202[]
                    _frontier_to_sparse_8202 = glam_release!(_frontier_to_sparse_8202, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_alt_8191, 0), finch_size(_frontier_alt_8191, 1), ))
                    (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_4fed15e7a7f1406bb7c2b220e2ceab80(_frontier_alt_8191, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_use_dense_8196, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_8191, 0), finch_size(_frontier_alt_8191, 1))
                else
                    _frontier_to_sparse_8202 = glam_release!(_frontier_to_sparse_8202, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_frontier_8178, 0), finch_size(_frontier_8178, 1), ))
                (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_75790eb0760648ea9a6b6911feece4b3(_frontier_8178, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_alt_8191, _frontier_use_dense_8196, G, level, level_idx, unvisited, frontier, finch_size(_frontier_8178, 0), finch_size(_frontier_8178, 1))
            end
        end
        _frontier_in_dense_8194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_in_dense_8194, _frontier_use_dense_8196, G, frontier, level, level_idx, unvisited, ) = kernel_d315f56da4f14f5aa7b7b7489edfbe6d(_frontier_use_dense_8196, level_idx, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, G, frontier, level, unvisited, _frontier_in_dense_8194)
        if _frontier_use_dense_8196[]
            _frontier_use_dense_8196 = glam_release!(_frontier_use_dense_8196, glam_args)
            __frontier_alt_8191_stored_8223 = glam_nnz(_frontier_alt_8191, __frontier_alt_8191_nnz_count_8195, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_in_dense_8194, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_e16a838796b14531b84b06992476d0a3(__frontier_alt_8191_stored_8223, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_in_dense_8194, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_8191_stored_8223 = glam_release!(__frontier_alt_8191_stored_8223, glam_args)
        else
            _frontier_use_dense_8196 = glam_release!(_frontier_use_dense_8196, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_in_dense_8194, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_6ff1aca3f87444589c777c2d52190f17(frontier, __frontier_8178_alt_8203, __frontier_8178_in_dense_8206, _G_stored_8209, _G_stored_8217, _frontier_8178, _frontier_alt_8191, _frontier_in_dense_8194, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_8178_alt_8203_nnz_count_8207 = glam_release!(___frontier_8178_alt_8203_nnz_count_8207, glam_args)
    __frontier_8178_alt_8203 = glam_release!(__frontier_8178_alt_8203, glam_args)
    __frontier_alt_8191_nnz_count_8195 = glam_release!(__frontier_alt_8191_nnz_count_8195, glam_args)
    _G_stored_8209 = glam_release!(_G_stored_8209, glam_args)
    _G_stored_8217 = glam_release!(_G_stored_8217, glam_args)
    _frontier_8178 = glam_release!(_frontier_8178, glam_args)
    _frontier_alt_8191 = glam_release!(_frontier_alt_8191, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_8194[]
        _frontier_in_dense_8194 = glam_release!(_frontier_in_dense_8194, glam_args)
    else
        _frontier_in_dense_8194 = glam_release!(_frontier_in_dense_8194, glam_args)
    end
    if __frontier_8178_in_dense_8206[]
        __frontier_8178_in_dense_8206 = glam_release!(__frontier_8178_in_dense_8206, glam_args)
    else
        __frontier_8178_in_dense_8206 = glam_release!(__frontier_8178_in_dense_8206, glam_args)
    end
    return (level, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_bfs(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
