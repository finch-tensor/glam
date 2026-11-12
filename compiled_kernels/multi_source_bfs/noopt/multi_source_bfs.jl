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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_76b6273a1ff34e8bb9977096cd081f60_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= false
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v0[v18,v17]
                    if !isequal(v19,false)
                        v4[v18,v17] <<Finch.initwrite(false)>>= v19
                    end
                end
            end
        end
        for v20 = 1:v9
            for v21 = 1:v10
                v1[v21,v20] := true
            end
        end
        v5[] := 1
        v6[] := true
        return v2,v4,v3,v5,v6,v1
    end
end)

function kernel_76b6273a1ff34e8bb9977096cd081f60(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_76b6273a1ff34e8bb9977096cd081f60_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 1
# arguments: #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8503 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#8493, #frontier_alt#8500, #frontier_in_dense#8503, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_4ea42316334b426d9505c93961e056ba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := false
        return v0,v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

function kernel_4ea42316334b426d9505c93961e056ba(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_4ea42316334b426d9505c93961e056ba_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8503 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #frontier#8493, #frontier_alt#8500, #frontier_in_dense#8503, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_07cf07e9c3734a0998f0a947eae3fa66_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_07cf07e9c3734a0998f0a947eae3fa66(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_07cf07e9c3734a0998f0a947eae3fa66_scalars(v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_55c6e4c726bf45e892724c17cb1d4feb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v1[v25,v24]
                    v0[v25,v24] |= (v26 * v2[])
                    v3[v25,v24] &= !(v26)
                end
            end
        end
        return v4,v5,v6,v7,v1,v8,v9,v0,v2,v3
    end
end)

function kernel_55c6e4c726bf45e892724c17cb1d4feb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_55c6e4c726bf45e892724c17cb1d4feb_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: ##frontier_alt#8500_size#8524 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#8525 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8500_size#8526 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#8527 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#8529 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8493_alt#8516_size#8522 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8493_alt#8516_size#8523 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_est#8530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8493_use_dense#8521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_use_dense#8521, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_2f9d1a8f359a48089ef5af9556fccaac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v18[] := (v17[] > (0.04 * (v6[] * v7[])))
        return v8,v18,v4,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_2f9d1a8f359a48089ef5af9556fccaac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_2f9d1a8f359a48089ef5af9556fccaac_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#8493_alt#8516_nnz_count#8520 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8493_alt#8516, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited, ###frontier#8493_alt#8516_nnz_count#8520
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
    Finch.@finch_kernel function kernel_c93c47698bc742409b45e45dc62a3043_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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

function kernel_c93c47698bc742409b45e45dc62a3043(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_c93c47698bc742409b45e45dc62a3043_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 6
# arguments: ###frontier#8493_alt#8516_stored#8531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8493_alt#8516_stored#8532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8493_alt#8516_size#8533 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8493_alt#8516_size#8534 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_use_dense#8521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8493_to_sparse#8535 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_to_sparse#8535, ##frontier#8493_use_dense#8521, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f9f9a985d76a4d81832bff62b6e30475_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v15,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_f9f9a985d76a4d81832bff62b6e30475(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_f9f9a985d76a4d81832bff62b6e30475_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, glam_s_v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_use_dense#8521 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_use_dense#8521, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_f1f5f2efd23e476ba8e87fefcaba7a66_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_f1f5f2efd23e476ba8e87fefcaba7a66(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_f1f5f2efd23e476ba8e87fefcaba7a66_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, v12)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 8
# arguments: #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_use_dense#8521 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_use_dense#8521, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_0d7f9ae2c8984ca79c252fc421047c49_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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

function kernel_0d7f9ae2c8984ca79c252fc421047c49(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v14)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_0d7f9ae2c8984ca79c252fc421047c49_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v14)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 9
# arguments: ##frontier#8493_use_dense#8521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_471b832409664323981699a6cec0c7b7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_471b832409664323981699a6cec0c7b7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_471b832409664323981699a6cec0c7b7_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_33efa45f45cb4d31a43d0d6b585093b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_33efa45f45cb4d31a43d0d6b585093b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_33efa45f45cb4d31a43d0d6b585093b8_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 11
# arguments: #frontier_stored#8539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#8540 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#8541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#8542 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#8544 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8493_alt#8516_size#8537 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8493_alt#8516_size#8538 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_est#8545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8493_use_dense#8536 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_use_dense#8536, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_008d2bbcce574492bbb6bc96fc7b0fda_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v18[] := (v17[] > (0.04 * (v6[] * v7[])))
        return v8,v18,v9,v4,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_008d2bbcce574492bbb6bc96fc7b0fda(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_008d2bbcce574492bbb6bc96fc7b0fda_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, v10, v11, v12, v13, v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#8493_alt#8516_nnz_count#8520 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8493_alt#8516, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited, ###frontier#8493_alt#8516_nnz_count#8520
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
    Finch.@finch_kernel function kernel_c7d3a1b56aad4561bbafe0a73fd436e6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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

function kernel_c7d3a1b56aad4561bbafe0a73fd436e6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v14)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_c7d3a1b56aad4561bbafe0a73fd436e6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, v11, v12, v14)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 13
# arguments: ###frontier#8493_alt#8516_stored#8546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8493_alt#8516_stored#8547 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8493_alt#8516_size#8548 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8493_alt#8516_size#8549 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_use_dense#8536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8493_to_sparse#8550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_to_sparse#8550, ##frontier#8493_use_dense#8536, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
# reuses kernel_f9f9a985d76a4d81832bff62b6e30475

# block kernel 14
# arguments: ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_use_dense#8536 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_use_dense#8536, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
# reuses kernel_f1f5f2efd23e476ba8e87fefcaba7a66

# block kernel 15
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_use_dense#8536 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_use_dense#8536, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_bf395459d4f74acc8b52c16ab27a5d5f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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

function kernel_bf395459d4f74acc8b52c16ab27a5d5f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v14)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_bf395459d4f74acc8b52c16ab27a5d5f_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v14)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 16
# arguments: ##frontier#8493_use_dense#8536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited
# reuses kernel_471b832409664323981699a6cec0c7b7

# block kernel 17
# arguments: ##frontier#8493_stored#8508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8493_stored#8509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8500_size#8506 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8500_size#8507 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#8510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_409c135f3fa647c38d68b5dd2a0a785b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v16[] := (v15[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14
    end
end)

function kernel_409c135f3fa647c38d68b5dd2a0a785b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_409c135f3fa647c38d68b5dd2a0a785b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 18
# arguments: ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#8500_nnz_count#8504 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited, ##frontier_alt#8500_nnz_count#8504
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
    Finch.@finch_kernel function kernel_358fdaa4b3134b6692e0ae92d3247d8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_358fdaa4b3134b6692e0ae92d3247d8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_358fdaa4b3134b6692e0ae92d3247d8c_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 19
# arguments: ##frontier_alt#8500_stored#8511 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8500_stored#8512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8500_size#8513 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8500_size#8514 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_to_sparse#8515, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_186f38b0f66d4bc48a7c49f07d63c250_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v7,v8,v9,v16,v15,v10,v11,v12,v13,v14
    end
end)

function kernel_186f38b0f66d4bc48a7c49f07d63c250(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_186f38b0f66d4bc48a7c49f07d63c250_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_e939ecc3062c4bbd92b9d2ab947ba051_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_e939ecc3062c4bbd92b9d2ab947ba051(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_e939ecc3062c4bbd92b9d2ab947ba051_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 21
# arguments: ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
# reuses kernel_e939ecc3062c4bbd92b9d2ab947ba051

# block kernel 22
# arguments: ##frontier#8493_stored#8508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8493_stored#8509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8500_size#8506 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8500_size#8507 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#8510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
# reuses kernel_409c135f3fa647c38d68b5dd2a0a785b

# block kernel 23
# arguments: #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#8500_nnz_count#8504 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, G, frontier, level, level_idx, unvisited, ##frontier_alt#8500_nnz_count#8504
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
    Finch.@finch_kernel function kernel_0df6933af4b14f9681dca5e111b30cc7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_0df6933af4b14f9681dca5e111b30cc7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_0df6933af4b14f9681dca5e111b30cc7_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 24
# arguments: ##frontier_alt#8500_stored#8511 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8500_stored#8512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8500_size#8513 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8500_size#8514 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_to_sparse#8515, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
# reuses kernel_186f38b0f66d4bc48a7c49f07d63c250

# block kernel 25
# arguments: #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_b86fbbe945e045bfa00fc3335edb5b4b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_b86fbbe945e045bfa00fc3335edb5b4b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_b86fbbe945e045bfa00fc3335edb5b4b_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 26
# arguments: #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_bb8591f076584eceae5fbca895b537b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

function kernel_bb8591f076584eceae5fbca895b537b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_bb8591f076584eceae5fbca895b537b8_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v12, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 27
# arguments: #frontier_use_dense#8505 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8503 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_in_dense#8503, #frontier_use_dense#8505, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_333c22427d834702b068ef8bce1ace01_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v12,v0,v8,v9,v10,v1,v11
    end
end)

function kernel_333c22427d834702b068ef8bce1ace01(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_333c22427d834702b068ef8bce1ace01_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 28
# arguments: ##frontier_alt#8500_stored#8556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8503 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_in_dense#8503, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_365759ca30cd418d81bd6948723e3865_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13,v12
    end
end)

function kernel_365759ca30cd418d81bd6948723e3865(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_365759ca30cd418d81bd6948723e3865_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_alt#8516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8493_in_dense#8519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8493 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8500 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8503 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8493_alt#8516, ##frontier#8493_in_dense#8519, #G_stored#8528, #G_stored#8543, #frontier#8493, #frontier_alt#8500, #frontier_in_dense#8503, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_ee4f315b0d1940ebab1335e7c3e3de6b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                v12[] |= v0[v28,v27]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

function kernel_ee4f315b0d1940ebab1335e7c3e3de6b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_ee4f315b0d1940ebab1335e7c3e3de6b_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, v11, glam_s_v12, v13, v14)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_bfs(G, S)
    local nS0, nG0, level, unvisited, frontier, level_idx, nonempty, _init_arg_8494, _init_arg_8495, _frontier_8493, _init_arg_8501, _init_arg_8502, _frontier_alt_8500, __frontier_alt_8500_nnz_count_8504, _frontier_in_dense_8503, _init_arg_8517, _init_arg_8518, __frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, ___frontier_8493_alt_8516_size_8522, ___frontier_8493_alt_8516_size_8523, __frontier_alt_8500_size_8524, _unvisited_size_8525, __frontier_alt_8500_size_8526, _G_size_8527, _unvisited_size_8529, __frontier_8493_est_8530, __frontier_8493_use_dense_8521, ___frontier_8493_alt_8516_stored_8531, ___frontier_8493_alt_8516_stored_8532, ___frontier_8493_alt_8516_size_8533, ___frontier_8493_alt_8516_size_8534, __frontier_8493_to_sparse_8535, ___frontier_8493_alt_8516_size_8537, ___frontier_8493_alt_8516_size_8538, _frontier_stored_8539, _unvisited_size_8540, _frontier_stored_8541, _G_size_8542, _unvisited_size_8544, __frontier_8493_est_8545, __frontier_8493_use_dense_8536, ___frontier_8493_alt_8516_stored_8546, ___frontier_8493_alt_8516_stored_8547, ___frontier_8493_alt_8516_size_8548, ___frontier_8493_alt_8516_size_8549, __frontier_8493_to_sparse_8550, __frontier_alt_8500_size_8506, __frontier_alt_8500_size_8507, __frontier_8493_stored_8508, __frontier_8493_stored_8509, _frontier_est_8510, _frontier_use_dense_8505, __frontier_alt_8500_stored_8511, __frontier_alt_8500_stored_8512, __frontier_alt_8500_size_8513, __frontier_alt_8500_size_8514, _frontier_to_sparse_8515, __frontier_alt_8500_stored_8556
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_76b6273a1ff34e8bb9977096cd081f60(S, unvisited, G, level, frontier, level_idx, nonempty, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_8494 = glam_size(frontier, 0)
    _init_arg_8495 = glam_size(frontier, 1)
    _frontier_8493 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8494[]) * Int(_init_arg_8495[]))), Int(_init_arg_8495[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8494[]) + 1)), zeros(Bool, Int(_init_arg_8494[]) * Int(_init_arg_8495[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8494[])))
    _init_arg_8494 = glam_release!(_init_arg_8494, glam_args)
    _init_arg_8495 = glam_release!(_init_arg_8495, glam_args)
    _init_arg_8501 = glam_size(frontier, 0)
    _init_arg_8502 = glam_size(frontier, 1)
    _frontier_alt_8500 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8501[]) * Int(_init_arg_8502[]))), Int(_init_arg_8502[])), Int(_init_arg_8501[])))
    _init_arg_8501 = glam_release!(_init_arg_8501, glam_args)
    _init_arg_8502 = glam_release!(_init_arg_8502, glam_args)
    __frontier_alt_8500_nnz_count_8504 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_8503 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_8493, _frontier_alt_8500, _frontier_in_dense_8503, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_4ea42316334b426d9505c93961e056ba(_frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_8503)
    _init_arg_8517 = glam_size(_frontier_8493, 0)
    _init_arg_8518 = glam_size(_frontier_8493, 1)
    __frontier_8493_alt_8516 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8517[]) * Int(_init_arg_8518[]))), Int(_init_arg_8518[])), Int(_init_arg_8517[])))
    _init_arg_8517 = glam_release!(_init_arg_8517, glam_args)
    _init_arg_8518 = glam_release!(_init_arg_8518, glam_args)
    ___frontier_8493_alt_8516_nnz_count_8520 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_8493_in_dense_8519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _frontier_8493, _frontier_alt_8500, _frontier_in_dense_8503, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_07cf07e9c3734a0998f0a947eae3fa66(__frontier_8493_alt_8516, _frontier_8493, _frontier_alt_8500, _frontier_in_dense_8503, G, frontier, level, level_idx, nonempty, unvisited, __frontier_8493_in_dense_8519)
    _G_stored_8528 = glam_dimension_size(G, 1)
    _G_stored_8543 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_8493_in_dense_8519 = glam_release!(__frontier_8493_in_dense_8519, glam_args)
        if _frontier_in_dense_8503[]
            _frontier_in_dense_8503 = glam_release!(_frontier_in_dense_8503, glam_args)
            (__frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_55c6e4c726bf45e892724c17cb1d4feb(level, _frontier_alt_8500, level_idx, unvisited, __frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, G, frontier, finch_size(level, 0), finch_size(level, 1))
            ___frontier_8493_alt_8516_size_8522 = glam_size(__frontier_8493_alt_8516, 0)
            ___frontier_8493_alt_8516_size_8523 = glam_size(__frontier_8493_alt_8516, 1)
            __frontier_alt_8500_size_8524 = glam_size(_frontier_alt_8500, 0)
            _unvisited_size_8525 = glam_size(unvisited, 0)
            __frontier_alt_8500_size_8526 = glam_size(_frontier_alt_8500, 1)
            _G_size_8527 = glam_size(G, 0)
            _unvisited_size_8529 = glam_size(unvisited, 1)
            __frontier_8493_est_8530 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_8493_use_dense_8521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8493_alt_8516, __frontier_8493_use_dense_8521, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_2f9d1a8f359a48089ef5af9556fccaac(__frontier_alt_8500_size_8524, _unvisited_size_8525, __frontier_alt_8500_size_8526, _G_size_8527, _G_stored_8528, _unvisited_size_8529, ___frontier_8493_alt_8516_size_8522, ___frontier_8493_alt_8516_size_8523, __frontier_8493_alt_8516, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, __frontier_8493_est_8530, __frontier_8493_use_dense_8521)
            ___frontier_8493_alt_8516_size_8522 = glam_release!(___frontier_8493_alt_8516_size_8522, glam_args)
            ___frontier_8493_alt_8516_size_8523 = glam_release!(___frontier_8493_alt_8516_size_8523, glam_args)
            __frontier_8493_est_8530 = glam_release!(__frontier_8493_est_8530, glam_args)
            __frontier_alt_8500_size_8524 = glam_release!(__frontier_alt_8500_size_8524, glam_args)
            __frontier_alt_8500_size_8526 = glam_release!(__frontier_alt_8500_size_8526, glam_args)
            _G_size_8527 = glam_release!(_G_size_8527, glam_args)
            _unvisited_size_8525 = glam_release!(_unvisited_size_8525, glam_args)
            _unvisited_size_8529 = glam_release!(_unvisited_size_8529, glam_args)
            if __frontier_8493_use_dense_8521[]
                ___frontier_8493_alt_8516_nnz_count_8520 = glam_release!(___frontier_8493_alt_8516_nnz_count_8520, glam_args)
                __frontier_8493_alt_8516 = glam_release!(__frontier_8493_alt_8516, glam_args)
                __frontier_8493_alt_8516 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_8500, 0), finch_size(G, 1), ))
                ___frontier_8493_alt_8516_nnz_count_8520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ___frontier_8493_alt_8516_nnz_count_8520, ) = kernel_c93c47698bc742409b45e45dc62a3043(_frontier_alt_8500, G, unvisited, _G_stored_8528, _G_stored_8543, _frontier_8493, frontier, level, level_idx, __frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, finch_size(_frontier_alt_8500, 0), finch_size(_frontier_alt_8500, 1), finch_size(G, 1))
                __frontier_8493_use_dense_8521 = glam_release!(__frontier_8493_use_dense_8521, glam_args)
                ___frontier_8493_alt_8516_stored_8531 = glam_nnz(__frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, 0)
                ___frontier_8493_alt_8516_stored_8532 = glam_nnz(__frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, 1)
                ___frontier_8493_alt_8516_size_8533 = glam_size(__frontier_8493_alt_8516, 0)
                ___frontier_8493_alt_8516_size_8534 = glam_size(__frontier_8493_alt_8516, 1)
                __frontier_8493_use_dense_8521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_8493_to_sparse_8535 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8493_alt_8516, __frontier_8493_to_sparse_8535, __frontier_8493_use_dense_8521, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_f9f9a985d76a4d81832bff62b6e30475(___frontier_8493_alt_8516_stored_8531, ___frontier_8493_alt_8516_stored_8532, ___frontier_8493_alt_8516_size_8533, ___frontier_8493_alt_8516_size_8534, __frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, __frontier_8493_use_dense_8521, __frontier_8493_to_sparse_8535)
                ___frontier_8493_alt_8516_size_8533 = glam_release!(___frontier_8493_alt_8516_size_8533, glam_args)
                ___frontier_8493_alt_8516_size_8534 = glam_release!(___frontier_8493_alt_8516_size_8534, glam_args)
                ___frontier_8493_alt_8516_stored_8531 = glam_release!(___frontier_8493_alt_8516_stored_8531, glam_args)
                ___frontier_8493_alt_8516_stored_8532 = glam_release!(___frontier_8493_alt_8516_stored_8532, glam_args)
                if __frontier_8493_to_sparse_8535[]
                    __frontier_8493_to_sparse_8535 = glam_release!(__frontier_8493_to_sparse_8535, glam_args)
                    _frontier_8493 = glam_release!(_frontier_8493, glam_args)
                    _frontier_8493 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1), ))
                    (__frontier_8493_alt_8516, __frontier_8493_use_dense_8521, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_f1f5f2efd23e476ba8e87fefcaba7a66(__frontier_8493_alt_8516, __frontier_8493_use_dense_8521, _G_stored_8528, _G_stored_8543, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, _frontier_8493, finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1))
                else
                    __frontier_8493_to_sparse_8535 = glam_release!(__frontier_8493_to_sparse_8535, glam_args)
                end
            else
                _frontier_8493 = glam_release!(_frontier_8493, glam_args)
                _frontier_8493 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_8500, 0), finch_size(G, 1), ))
                (__frontier_8493_alt_8516, __frontier_8493_use_dense_8521, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_0d7f9ae2c8984ca79c252fc421047c49(_frontier_alt_8500, G, unvisited, __frontier_8493_alt_8516, __frontier_8493_use_dense_8521, _G_stored_8528, _G_stored_8543, frontier, level, level_idx, _frontier_8493, finch_size(_frontier_alt_8500, 0), finch_size(_frontier_alt_8500, 1), finch_size(G, 1))
            end
            __frontier_8493_in_dense_8519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_471b832409664323981699a6cec0c7b7(__frontier_8493_use_dense_8521, __frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, __frontier_8493_in_dense_8519)
            __frontier_8493_use_dense_8521 = glam_release!(__frontier_8493_use_dense_8521, glam_args)
        else
            _frontier_in_dense_8503 = glam_release!(_frontier_in_dense_8503, glam_args)
            (__frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_33efa45f45cb4d31a43d0d6b585093b8(level, frontier, level_idx, unvisited, __frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, finch_size(level, 0), finch_size(level, 1))
            ___frontier_8493_alt_8516_size_8537 = glam_size(__frontier_8493_alt_8516, 0)
            ___frontier_8493_alt_8516_size_8538 = glam_size(__frontier_8493_alt_8516, 1)
            _frontier_stored_8539 = glam_dimension_size(frontier, 0)
            _unvisited_size_8540 = glam_size(unvisited, 0)
            _frontier_stored_8541 = glam_dimension_size(frontier, 1)
            _G_size_8542 = glam_size(G, 0)
            _unvisited_size_8544 = glam_size(unvisited, 1)
            __frontier_8493_est_8545 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_8493_use_dense_8536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8493_alt_8516, __frontier_8493_use_dense_8536, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_008d2bbcce574492bbb6bc96fc7b0fda(_frontier_stored_8539, _unvisited_size_8540, _frontier_stored_8541, _G_size_8542, _G_stored_8543, _unvisited_size_8544, ___frontier_8493_alt_8516_size_8537, ___frontier_8493_alt_8516_size_8538, __frontier_8493_alt_8516, _G_stored_8528, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, __frontier_8493_est_8545, __frontier_8493_use_dense_8536)
            ___frontier_8493_alt_8516_size_8537 = glam_release!(___frontier_8493_alt_8516_size_8537, glam_args)
            ___frontier_8493_alt_8516_size_8538 = glam_release!(___frontier_8493_alt_8516_size_8538, glam_args)
            __frontier_8493_est_8545 = glam_release!(__frontier_8493_est_8545, glam_args)
            _G_size_8542 = glam_release!(_G_size_8542, glam_args)
            _frontier_stored_8539 = glam_release!(_frontier_stored_8539, glam_args)
            _frontier_stored_8541 = glam_release!(_frontier_stored_8541, glam_args)
            _unvisited_size_8540 = glam_release!(_unvisited_size_8540, glam_args)
            _unvisited_size_8544 = glam_release!(_unvisited_size_8544, glam_args)
            if __frontier_8493_use_dense_8536[]
                ___frontier_8493_alt_8516_nnz_count_8520 = glam_release!(___frontier_8493_alt_8516_nnz_count_8520, glam_args)
                __frontier_8493_alt_8516 = glam_release!(__frontier_8493_alt_8516, glam_args)
                __frontier_8493_alt_8516 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                ___frontier_8493_alt_8516_nnz_count_8520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ___frontier_8493_alt_8516_nnz_count_8520, ) = kernel_c7d3a1b56aad4561bbafe0a73fd436e6(frontier, G, unvisited, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, level, level_idx, __frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                __frontier_8493_use_dense_8536 = glam_release!(__frontier_8493_use_dense_8536, glam_args)
                ___frontier_8493_alt_8516_stored_8546 = glam_nnz(__frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, 0)
                ___frontier_8493_alt_8516_stored_8547 = glam_nnz(__frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, 1)
                ___frontier_8493_alt_8516_size_8548 = glam_size(__frontier_8493_alt_8516, 0)
                ___frontier_8493_alt_8516_size_8549 = glam_size(__frontier_8493_alt_8516, 1)
                __frontier_8493_use_dense_8536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_8493_to_sparse_8550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8493_alt_8516, __frontier_8493_to_sparse_8550, __frontier_8493_use_dense_8536, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_f9f9a985d76a4d81832bff62b6e30475(___frontier_8493_alt_8516_stored_8546, ___frontier_8493_alt_8516_stored_8547, ___frontier_8493_alt_8516_size_8548, ___frontier_8493_alt_8516_size_8549, __frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, __frontier_8493_use_dense_8536, __frontier_8493_to_sparse_8550)
                ___frontier_8493_alt_8516_size_8548 = glam_release!(___frontier_8493_alt_8516_size_8548, glam_args)
                ___frontier_8493_alt_8516_size_8549 = glam_release!(___frontier_8493_alt_8516_size_8549, glam_args)
                ___frontier_8493_alt_8516_stored_8546 = glam_release!(___frontier_8493_alt_8516_stored_8546, glam_args)
                ___frontier_8493_alt_8516_stored_8547 = glam_release!(___frontier_8493_alt_8516_stored_8547, glam_args)
                if __frontier_8493_to_sparse_8550[]
                    __frontier_8493_to_sparse_8550 = glam_release!(__frontier_8493_to_sparse_8550, glam_args)
                    _frontier_8493 = glam_release!(_frontier_8493, glam_args)
                    _frontier_8493 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1), ))
                    (__frontier_8493_alt_8516, __frontier_8493_use_dense_8536, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_f1f5f2efd23e476ba8e87fefcaba7a66(__frontier_8493_alt_8516, __frontier_8493_use_dense_8536, _G_stored_8528, _G_stored_8543, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, _frontier_8493, finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1))
                else
                    __frontier_8493_to_sparse_8550 = glam_release!(__frontier_8493_to_sparse_8550, glam_args)
                end
            else
                _frontier_8493 = glam_release!(_frontier_8493, glam_args)
                _frontier_8493 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                (__frontier_8493_alt_8516, __frontier_8493_use_dense_8536, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_bf395459d4f74acc8b52c16ab27a5d5f(frontier, G, unvisited, __frontier_8493_alt_8516, __frontier_8493_use_dense_8536, _G_stored_8528, _G_stored_8543, _frontier_alt_8500, level, level_idx, _frontier_8493, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
            end
            __frontier_8493_in_dense_8519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, ) = kernel_471b832409664323981699a6cec0c7b7(__frontier_8493_use_dense_8536, __frontier_8493_alt_8516, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, __frontier_8493_in_dense_8519)
            __frontier_8493_use_dense_8536 = glam_release!(__frontier_8493_use_dense_8536, glam_args)
        end
        __frontier_alt_8500_size_8506 = glam_size(_frontier_alt_8500, 0)
        __frontier_alt_8500_size_8507 = glam_size(_frontier_alt_8500, 1)
        if __frontier_8493_in_dense_8519[]
            __frontier_8493_stored_8508 = glam_nnz(__frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, 0)
            __frontier_8493_stored_8509 = glam_nnz(__frontier_8493_alt_8516, ___frontier_8493_alt_8516_nnz_count_8520, 1)
            _frontier_est_8510 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_8505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_409c135f3fa647c38d68b5dd2a0a785b(__frontier_8493_stored_8508, __frontier_8493_stored_8509, __frontier_alt_8500_size_8506, __frontier_alt_8500_size_8507, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, _frontier_est_8510, _frontier_use_dense_8505)
            __frontier_8493_stored_8508 = glam_release!(__frontier_8493_stored_8508, glam_args)
            __frontier_8493_stored_8509 = glam_release!(__frontier_8493_stored_8509, glam_args)
            __frontier_alt_8500_size_8506 = glam_release!(__frontier_alt_8500_size_8506, glam_args)
            __frontier_alt_8500_size_8507 = glam_release!(__frontier_alt_8500_size_8507, glam_args)
            _frontier_est_8510 = glam_release!(_frontier_est_8510, glam_args)
            if _frontier_use_dense_8505[]
                __frontier_alt_8500_nnz_count_8504 = glam_release!(__frontier_alt_8500_nnz_count_8504, glam_args)
                _frontier_alt_8500 = glam_release!(_frontier_alt_8500, glam_args)
                _frontier_alt_8500 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1), ))
                __frontier_alt_8500_nnz_count_8504 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, __frontier_alt_8500_nnz_count_8504, ) = kernel_358fdaa4b3134b6692e0ae92d3247d8c(__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, G, frontier, level, level_idx, unvisited, _frontier_alt_8500, __frontier_alt_8500_nnz_count_8504, finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1))
                _frontier_use_dense_8505 = glam_release!(_frontier_use_dense_8505, glam_args)
                __frontier_alt_8500_stored_8511 = glam_nnz(_frontier_alt_8500, __frontier_alt_8500_nnz_count_8504, 0)
                __frontier_alt_8500_stored_8512 = glam_nnz(_frontier_alt_8500, __frontier_alt_8500_nnz_count_8504, 1)
                __frontier_alt_8500_size_8513 = glam_size(_frontier_alt_8500, 0)
                __frontier_alt_8500_size_8514 = glam_size(_frontier_alt_8500, 1)
                _frontier_use_dense_8505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_8515 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_to_sparse_8515, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_186f38b0f66d4bc48a7c49f07d63c250(__frontier_alt_8500_stored_8511, __frontier_alt_8500_stored_8512, __frontier_alt_8500_size_8513, __frontier_alt_8500_size_8514, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, _frontier_use_dense_8505, _frontier_to_sparse_8515)
                __frontier_alt_8500_size_8513 = glam_release!(__frontier_alt_8500_size_8513, glam_args)
                __frontier_alt_8500_size_8514 = glam_release!(__frontier_alt_8500_size_8514, glam_args)
                __frontier_alt_8500_stored_8511 = glam_release!(__frontier_alt_8500_stored_8511, glam_args)
                __frontier_alt_8500_stored_8512 = glam_release!(__frontier_alt_8500_stored_8512, glam_args)
                if _frontier_to_sparse_8515[]
                    _frontier_to_sparse_8515 = glam_release!(_frontier_to_sparse_8515, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1), ))
                    (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_e939ecc3062c4bbd92b9d2ab947ba051(__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_use_dense_8505, G, level, level_idx, unvisited, frontier, finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1))
                else
                    _frontier_to_sparse_8515 = glam_release!(_frontier_to_sparse_8515, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1), ))
                (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_e939ecc3062c4bbd92b9d2ab947ba051(__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_use_dense_8505, G, level, level_idx, unvisited, frontier, finch_size(__frontier_8493_alt_8516, 0), finch_size(__frontier_8493_alt_8516, 1))
            end
        else
            __frontier_8493_stored_8508 = glam_dimension_size(_frontier_8493, 0)
            __frontier_8493_stored_8509 = glam_dimension_size(_frontier_8493, 1)
            _frontier_est_8510 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_8505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_409c135f3fa647c38d68b5dd2a0a785b(__frontier_8493_stored_8508, __frontier_8493_stored_8509, __frontier_alt_8500_size_8506, __frontier_alt_8500_size_8507, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, _frontier_est_8510, _frontier_use_dense_8505)
            __frontier_8493_stored_8508 = glam_release!(__frontier_8493_stored_8508, glam_args)
            __frontier_8493_stored_8509 = glam_release!(__frontier_8493_stored_8509, glam_args)
            __frontier_alt_8500_size_8506 = glam_release!(__frontier_alt_8500_size_8506, glam_args)
            __frontier_alt_8500_size_8507 = glam_release!(__frontier_alt_8500_size_8507, glam_args)
            _frontier_est_8510 = glam_release!(_frontier_est_8510, glam_args)
            if _frontier_use_dense_8505[]
                __frontier_alt_8500_nnz_count_8504 = glam_release!(__frontier_alt_8500_nnz_count_8504, glam_args)
                _frontier_alt_8500 = glam_release!(_frontier_alt_8500, glam_args)
                _frontier_alt_8500 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_8493, 0), finch_size(_frontier_8493, 1), ))
                __frontier_alt_8500_nnz_count_8504 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, __frontier_alt_8500_nnz_count_8504, ) = kernel_0df6933af4b14f9681dca5e111b30cc7(_frontier_8493, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, G, frontier, level, level_idx, unvisited, _frontier_alt_8500, __frontier_alt_8500_nnz_count_8504, finch_size(_frontier_8493, 0), finch_size(_frontier_8493, 1))
                _frontier_use_dense_8505 = glam_release!(_frontier_use_dense_8505, glam_args)
                __frontier_alt_8500_stored_8511 = glam_nnz(_frontier_alt_8500, __frontier_alt_8500_nnz_count_8504, 0)
                __frontier_alt_8500_stored_8512 = glam_nnz(_frontier_alt_8500, __frontier_alt_8500_nnz_count_8504, 1)
                __frontier_alt_8500_size_8513 = glam_size(_frontier_alt_8500, 0)
                __frontier_alt_8500_size_8514 = glam_size(_frontier_alt_8500, 1)
                _frontier_use_dense_8505 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_8515 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_to_sparse_8515, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_186f38b0f66d4bc48a7c49f07d63c250(__frontier_alt_8500_stored_8511, __frontier_alt_8500_stored_8512, __frontier_alt_8500_size_8513, __frontier_alt_8500_size_8514, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, level_idx, unvisited, _frontier_use_dense_8505, _frontier_to_sparse_8515)
                __frontier_alt_8500_size_8513 = glam_release!(__frontier_alt_8500_size_8513, glam_args)
                __frontier_alt_8500_size_8514 = glam_release!(__frontier_alt_8500_size_8514, glam_args)
                __frontier_alt_8500_stored_8511 = glam_release!(__frontier_alt_8500_stored_8511, glam_args)
                __frontier_alt_8500_stored_8512 = glam_release!(__frontier_alt_8500_stored_8512, glam_args)
                if _frontier_to_sparse_8515[]
                    _frontier_to_sparse_8515 = glam_release!(_frontier_to_sparse_8515, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_8500, 0), finch_size(_frontier_alt_8500, 1), ))
                    (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_b86fbbe945e045bfa00fc3335edb5b4b(_frontier_alt_8500, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_use_dense_8505, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_8500, 0), finch_size(_frontier_alt_8500, 1))
                else
                    _frontier_to_sparse_8515 = glam_release!(_frontier_to_sparse_8515, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_8493, 0), finch_size(_frontier_8493, 1), ))
                (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_bb8591f076584eceae5fbca895b537b8(_frontier_8493, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_alt_8500, _frontier_use_dense_8505, G, level, level_idx, unvisited, frontier, finch_size(_frontier_8493, 0), finch_size(_frontier_8493, 1))
            end
        end
        _frontier_in_dense_8503 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_in_dense_8503, _frontier_use_dense_8505, G, frontier, level, level_idx, unvisited, ) = kernel_333c22427d834702b068ef8bce1ace01(_frontier_use_dense_8505, level_idx, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, G, frontier, level, unvisited, _frontier_in_dense_8503)
        if _frontier_use_dense_8505[]
            _frontier_use_dense_8505 = glam_release!(_frontier_use_dense_8505, glam_args)
            __frontier_alt_8500_stored_8556 = glam_nnz(_frontier_alt_8500, __frontier_alt_8500_nnz_count_8504, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_in_dense_8503, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_365759ca30cd418d81bd6948723e3865(__frontier_alt_8500_stored_8556, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_in_dense_8503, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_8500_stored_8556 = glam_release!(__frontier_alt_8500_stored_8556, glam_args)
        else
            _frontier_use_dense_8505 = glam_release!(_frontier_use_dense_8505, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_in_dense_8503, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_ee4f315b0d1940ebab1335e7c3e3de6b(frontier, __frontier_8493_alt_8516, __frontier_8493_in_dense_8519, _G_stored_8528, _G_stored_8543, _frontier_8493, _frontier_alt_8500, _frontier_in_dense_8503, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_8493_alt_8516_nnz_count_8520 = glam_release!(___frontier_8493_alt_8516_nnz_count_8520, glam_args)
    __frontier_8493_alt_8516 = glam_release!(__frontier_8493_alt_8516, glam_args)
    __frontier_alt_8500_nnz_count_8504 = glam_release!(__frontier_alt_8500_nnz_count_8504, glam_args)
    _G_stored_8528 = glam_release!(_G_stored_8528, glam_args)
    _G_stored_8543 = glam_release!(_G_stored_8543, glam_args)
    _frontier_8493 = glam_release!(_frontier_8493, glam_args)
    _frontier_alt_8500 = glam_release!(_frontier_alt_8500, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_8503[]
        _frontier_in_dense_8503 = glam_release!(_frontier_in_dense_8503, glam_args)
    else
        _frontier_in_dense_8503 = glam_release!(_frontier_in_dense_8503, glam_args)
    end
    if __frontier_8493_in_dense_8519[]
        __frontier_8493_in_dense_8519 = glam_release!(__frontier_8493_in_dense_8519, glam_args)
    else
        __frontier_8493_in_dense_8519 = glam_release!(__frontier_8493_in_dense_8519, glam_args)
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
