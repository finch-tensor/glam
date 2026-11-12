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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#9964 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#9964
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
        v9 = 1
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_8942d17a9a824601bcf154fd884b2e34_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v4 .= false
        for v18 = 1:v8
            for v19 = 1:v9
                let v20 = v0[v19,v18]
                    if !isequal(v20,false)
                        v4[v19,v18] <<Finch.initwrite(false)>>= v20
                    end
                end
            end
        end
        v7 .= 0
        for v21 = 1:v10
            for v22 = 1:v11
                v1[v22,v21] := true
                v7[] += !isequal(true,false)
            end
        end
        v5[] := 1
        v6[] := true
        return v2,v4,v3,v5,v6,v1,v7
    end
end)

function kernel_8942d17a9a824601bcf154fd884b2e34(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_8942d17a9a824601bcf154fd884b2e34_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 1
# arguments: ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#9967, #G_T#9958, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_in_dense#9975, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c6a992f4c8634f5289576ea1a90327d9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_c6a992f4c8634f5289576ea1a90327d9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_c6a992f4c8634f5289576ea1a90327d9_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_in_dense#9975, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_17c1050ce55b46d4851129175e1a3bdf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_17c1050ce55b46d4851129175e1a3bdf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_17c1050ce55b46d4851129175e1a3bdf_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#9964 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10167 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#9964
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_5135aa71e5a94ab7bcd0f1ed0bbfc5dd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v1[v34,v33]
                    v0[v34,v33] |= (v35 * v2[])
                    v16[] += Finch.and(v3[v34,v33],v35)
                end
            end
        end
        v15[] += -(v16[])
        for v36 = 1:v17
            for v37 = 1:v18
                v3[v37,v36] &= !(v1[v37,v36])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v13,v14,v0,v2,v3,v15
    end
end)

function kernel_5135aa71e5a94ab7bcd0f1ed0bbfc5dd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_5135aa71e5a94ab7bcd0f1ed0bbfc5dd_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: #frontier_stored#9959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#9960 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#9961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#9962 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#9965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_size#9966 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#9968 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#9969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9971 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #push_pull_condition#9971, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_bdb4b30dfdb64c5fa0ba72547d329dd3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v23[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v24[] := (v22[] <= v23[])
        return v9,v10,v7,v11,v12,v13,v14,v4,v15,v16,v24,v17,v18,v19,v20,v21
    end
end)

function kernel_bdb4b30dfdb64c5fa0ba72547d329dd3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_bdb4b30dfdb64c5fa0ba72547d329dd3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: ##frontier_alt#9972_size#9996 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#9997 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9972_size#9998 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#9999 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10001 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#9994 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#9995 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_est#10002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_use_dense#9993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#9993, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_33b81bb4169e4a9a92d958f3112bdc1c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v23,v12,v4,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_33b81bb4169e4a9a92d958f3112bdc1c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_33b81bb4169e4a9a92d958f3112bdc1c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9954_alt#9988_nnz_count#9992 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited, ###frontier#9954_alt#9988_nnz_count#9992
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_6c9a894abb1148f88559ed66b48006a7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            v14[v35,v32] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35,v32])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],false)
            end
        end
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v0,v1,v11,v12,v13,v2,v15
    end
end)

function kernel_6c9a894abb1148f88559ed66b48006a7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_6c9a894abb1148f88559ed66b48006a7_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 7
# arguments: ###frontier#9954_alt#9988_stored#10003 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_stored#10004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_size#10005 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10006 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_use_dense#9993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9954_to_sparse#10007 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_to_sparse#10007, ##frontier#9954_use_dense#9993, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5eb4469ae9f040e08cd8d131653a6001_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v20,v19,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_5eb4469ae9f040e08cd8d131653a6001(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_results = kernel_5eb4469ae9f040e08cd8d131653a6001_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, glam_s_v20)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v19, glam_s_v19)
    glam_scalar_store!(v20, glam_s_v20)
    return map(x -> x === glam_s_v20 ? v20 : x === glam_s_v19 ? v19 : x === glam_s_v17 ? v17 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_use_dense#9993 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#9993, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_509350e1ae224df4a8c2e5d1d25d0789_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        v15[v33,v32] <<Finch.initwrite(false)>>= v34
                    end
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v15,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_509350e1ae224df4a8c2e5d1d25d0789(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_509350e1ae224df4a8c2e5d1d25d0789_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 9
# arguments: #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_use_dense#9993 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#9993, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_a31380fb516841af908df9b0f3d685c4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            let v36 = v2[v35,v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                        v15[v35,v32] |= Finch.and(Finch.and(v34,v37),v36)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v0,v1,v12,v13,v14,v2
    end
end)

function kernel_a31380fb516841af908df9b0f3d685c4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_a31380fb516841af908df9b0f3d685c4_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 10
# arguments: ##frontier#9954_use_dense#9993 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b24631e281294d51b7470bb2c5f72c17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_b24631e281294d51b7470bb2c5f72c17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_b24631e281294d51b7470bb2c5f72c17_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ##frontier_alt#9972_size#10011 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10012 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_size#10013 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10014 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9972_size#10015 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_size#10009 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10010 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_est#10017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_use_dense#10008 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10008, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f6b6a49c55d74c43a2d0377feb7a14cd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v5,v8,v9,v10,v23,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_f6b6a49c55d74c43a2d0377feb7a14cd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_f6b6a49c55d74c43a2d0377feb7a14cd_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9954_alt#9988_nnz_count#9992 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#10737 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited, ###frontier#9954_alt#9988_nnz_count#9992
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_00f6283cf3594289a2d58558fa612c4b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= false
        v15 .= 0
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[v36,v33],v1[v36,v34]),v35)
                        end
                        v14[v34,v33] |= v16[]
                        v15[] += !isequal(v16[],false)
                    end
                end
            end
        end
        return v3,v4,v5,v14,v1,v6,v7,v8,v9,v0,v10,v11,v12,v13,v2,v15
    end
end)

function kernel_00f6283cf3594289a2d58558fa612c4b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_00f6283cf3594289a2d58558fa612c4b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 13
# arguments: ###frontier#9954_alt#9988_stored#10018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_stored#10019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_size#10020 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10021 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_use_dense#10008 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9954_to_sparse#10022 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_to_sparse#10022, ##frontier#9954_use_dense#10008, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_5eb4469ae9f040e08cd8d131653a6001

# block kernel 14
# arguments: ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_use_dense#10008 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10008, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_509350e1ae224df4a8c2e5d1d25d0789

# block kernel 15
# arguments: #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_use_dense#10008 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10791 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10008, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_71ed997850434d6a8c439b9cfeaf488b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[v36,v33],v1[v36,v34]),v35)
                        end
                        if !isequal(v16[],false)
                            v15[v34,v33] |= v16[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v15,v0,v11,v12,v13,v14,v2
    end
end)

function kernel_71ed997850434d6a8c439b9cfeaf488b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_71ed997850434d6a8c439b9cfeaf488b_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 16
# arguments: ##frontier#9954_use_dense#10008 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_b24631e281294d51b7470bb2c5f72c17

# block kernel 17
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#9964 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10224 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#9964
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ca21e3a3e51040cea30d26b53d332a38_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v1[v34,v33]
                    v0[v34,v33] |= (v35 * v2[])
                    v16[] += Finch.and(v3[v34,v33],v35)
                end
            end
        end
        v15[] += -(v16[])
        for v36 = 1:v17
            for v37 = 1:v18
                v3[v37,v36] &= !(v1[v37,v36])
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v2,v3,v15
    end
end)

function kernel_ca21e3a3e51040cea30d26b53d332a38(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_ca21e3a3e51040cea30d26b53d332a38_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 18
# arguments: #frontier_stored#9959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#9960 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#9961 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#9962 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#9965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_size#9966 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#9968 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#9969 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9971 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #push_pull_condition#9971, G, frontier, level, level_idx, unvisited
# reuses kernel_bdb4b30dfdb64c5fa0ba72547d329dd3

# block kernel 19
# arguments: #frontier_stored#10026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10027 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#10029 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10031 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10024 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10025 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_est#10032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_use_dense#10023 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10023, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_db386a1afc214a1c98723ca4ec8b6e22_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v23,v12,v13,v4,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_db386a1afc214a1c98723ca4ec8b6e22(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v20 = Finch.Scalar{0, Int64}(glam_scalar_value(v20))
    glam_s_v22 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v22))
    glam_s_v23 = Finch.Scalar{false, Bool}(glam_scalar_value(v23))
    glam_results = kernel_db386a1afc214a1c98723ca4ec8b6e22_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v22, glam_s_v22)
    glam_scalar_store!(v23, glam_s_v23)
    return map(x -> x === glam_s_v23 ? v23 : x === glam_s_v22 ? v22 : x === glam_s_v20 ? v20 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9954_alt#9988_nnz_count#9992 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited, ###frontier#9954_alt#9988_nnz_count#9992
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_0a4ae337cd8545e39a0e38848c5749f2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            v14[v35,v32] |= Finch.and(Finch.and(v34,v1[v35,v33]),v2[v35,v32])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],false)
            end
        end
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v1,v0,v12,v13,v2,v15
    end
end)

function kernel_0a4ae337cd8545e39a0e38848c5749f2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_0a4ae337cd8545e39a0e38848c5749f2_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 21
# arguments: ###frontier#9954_alt#9988_stored#10033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_stored#10034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_size#10035 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10036 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_use_dense#10023 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9954_to_sparse#10037 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_to_sparse#10037, ##frontier#9954_use_dense#10023, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_5eb4469ae9f040e08cd8d131653a6001

# block kernel 22
# arguments: ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_use_dense#10023 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10023, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_509350e1ae224df4a8c2e5d1d25d0789

# block kernel 23
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_use_dense#10023 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10023, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_cea547d355ce4ff8a67ffc6f9e3cef08_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= false
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v19
                            let v36 = v2[v35,v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(Finch.and(Finch.and(v34,v37),v36),false)
                                        v15[v35,v32] |= Finch.and(Finch.and(v34,v37),v36)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v15,v12,v1,v0,v13,v14,v2
    end
end)

function kernel_cea547d355ce4ff8a67ffc6f9e3cef08(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_cea547d355ce4ff8a67ffc6f9e3cef08_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 24
# arguments: ##frontier#9954_use_dense#10023 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_b24631e281294d51b7470bb2c5f72c17

# block kernel 25
# arguments: #frontier_stored#10041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#10042 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_size#10043 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#10044 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#10045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#10047 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10039 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10040 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_est#10048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_use_dense#10038 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10038, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6f7deb7610764bc59f68e6cd92fd1ea2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v24[] := (v23[] > (0.04 * (v7[] * v8[])))
        return v9,v5,v10,v11,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_6f7deb7610764bc59f68e6cd92fd1ea2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v21 = Finch.Scalar{0, Int64}(glam_scalar_value(v21))
    glam_s_v23 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v23))
    glam_s_v24 = Finch.Scalar{false, Bool}(glam_scalar_value(v24))
    glam_results = kernel_6f7deb7610764bc59f68e6cd92fd1ea2_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v21, glam_s_v21)
    glam_scalar_store!(v23, glam_s_v23)
    glam_scalar_store!(v24, glam_s_v24)
    return map(x -> x === glam_s_v24 ? v24 : x === glam_s_v23 ? v23 : x === glam_s_v21 ? v21 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 26
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9954_alt#9988_nnz_count#9992 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#11461 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited, ###frontier#9954_alt#9988_nnz_count#9992
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_ba5085ccb95040caaa0e9d0f33dd1dbf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v14 .= false
        v15 .= 0
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[Finch.follow(v36),v33],v1[v36,v34]),v35)
                        end
                        v14[v34,v33] |= v16[]
                        v15[] += !isequal(v16[],false)
                    end
                end
            end
        end
        return v3,v4,v5,v14,v1,v6,v7,v8,v9,v10,v11,v0,v12,v13,v2,v15
    end
end)

function kernel_ba5085ccb95040caaa0e9d0f33dd1dbf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_ba5085ccb95040caaa0e9d0f33dd1dbf_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 27
# arguments: ###frontier#9954_alt#9988_stored#10049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_stored#10050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9954_alt#9988_size#10051 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9954_alt#9988_size#10052 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_use_dense#10038 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9954_to_sparse#10053 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_to_sparse#10053, ##frontier#9954_use_dense#10038, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_5eb4469ae9f040e08cd8d131653a6001

# block kernel 28
# arguments: ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_use_dense#10038 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10038, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_509350e1ae224df4a8c2e5d1d25d0789

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_use_dense#10038 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11515 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_use_dense#10038, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.ShortCircuitScalar{false, Bool}()
        v17 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_93acb8b7957a424fab12c7b061726bbe_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= false
        for v33 = 1:v17
            for v34 = 1:v19
                let v35 = v2[v34,v33]
                    if !isequal(v35,false)
                        v16 .= false
                        for v36 = 1:v18
                            v16[] |= Finch.and(Finch.and(v0[Finch.follow(v36),v33],v1[v36,v34]),v35)
                        end
                        if !isequal(v16[],false)
                            v15[v34,v33] |= v16[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v1,v8,v9,v10,v15,v11,v12,v0,v13,v14,v2
    end
end)

function kernel_93acb8b7957a424fab12c7b061726bbe(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_93acb8b7957a424fab12c7b061726bbe_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 30
# arguments: ##frontier#9954_use_dense#10038 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited
# reuses kernel_b24631e281294d51b7470bb2c5f72c17

# block kernel 31
# arguments: ##frontier#9954_stored#9980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_stored#9981 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9972_size#9978 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9972_size#9979 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#9982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6c90252db4494885abf7187ce7bb930b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v19
    end
end)

function kernel_6c90252db4494885abf7187ce7bb930b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_6c90252db4494885abf7187ce7bb930b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#9972_nnz_count#9976 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited, ##frontier_alt#9972_nnz_count#9976
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_a4598c0864ee40e8898adc851c057627_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v15[v34,v33] <<Finch.initwrite(false)>>= v35
                    v16[] += !isequal(v35,false)
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v13,v14,v16
    end
end)

function kernel_a4598c0864ee40e8898adc851c057627(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_a4598c0864ee40e8898adc851c057627_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 33
# arguments: ##frontier_alt#9972_stored#9983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9972_stored#9984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9972_size#9985 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9972_size#9986 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#9987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_to_sparse#9987, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0c587449158249f1b9fb17e840f9d168_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v20,v15,v16,v17,v18,v19
    end
end)

function kernel_0c587449158249f1b9fb17e840f9d168(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_s_v20 = Finch.Scalar{false, Bool}(glam_scalar_value(v20))
    glam_s_v21 = Finch.Scalar{false, Bool}(glam_scalar_value(v21))
    glam_results = kernel_0c587449158249f1b9fb17e840f9d168_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v20, glam_s_v20)
    glam_scalar_store!(v21, glam_s_v21)
    return map(x -> x === glam_s_v21 ? v21 : x === glam_s_v20 ? v20 : x === glam_s_v18 ? v18 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 34
# arguments: ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_77500ec9b9984fd2afe3f9f99223d272_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v16,v13,v14,v15
    end
end)

function kernel_77500ec9b9984fd2afe3f9f99223d272(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_77500ec9b9984fd2afe3f9f99223d272_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 35
# arguments: ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
# reuses kernel_77500ec9b9984fd2afe3f9f99223d272

# block kernel 36
# arguments: ##frontier#9954_stored#9980 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_stored#9981 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9972_size#9978 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9972_size#9979 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#9982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
# reuses kernel_6c90252db4494885abf7187ce7bb930b

# block kernel 37
# arguments: #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#9972_nnz_count#9976 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, G, frontier, level, level_idx, unvisited, ##frontier_alt#9972_nnz_count#9976
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_822dc899d7c649ef94482d47f91b2be1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= false
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v15[v34,v33] <<Finch.initwrite(false)>>= v35
                    v16[] += !isequal(v35,false)
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v15,v10,v11,v12,v13,v14,v16
    end
end)

function kernel_822dc899d7c649ef94482d47f91b2be1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_822dc899d7c649ef94482d47f91b2be1_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 38
# arguments: ##frontier_alt#9972_stored#9983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9972_stored#9984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9972_size#9985 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9972_size#9986 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#9987 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_to_sparse#9987, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
# reuses kernel_0c587449158249f1b9fb17e840f9d168

# block kernel 39
# arguments: #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_d9f3bced857c4c2fadcc3442bc8f92d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v16,v13,v14,v15
    end
end)

function kernel_d9f3bced857c4c2fadcc3442bc8f92d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_d9f3bced857c4c2fadcc3442bc8f92d6_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 40
# arguments: #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_87743530e9ed48ecac40d6dffd7bafee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v16[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v16,v13,v14,v15
    end
end)

function kernel_87743530e9ed48ecac40d6dffd7bafee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_87743530e9ed48ecac40d6dffd7bafee_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 41
# arguments: #frontier_use_dense#9977 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_in_dense#9975, #frontier_use_dense#9977, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5a9ba300b70f48d28b9bf7be15ec1e8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v0,v13,v14,v15,v1,v16
    end
end)

function kernel_5a9ba300b70f48d28b9bf7be15ec1e8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_5a9ba300b70f48d28b9bf7be15ec1e8c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v15, v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: ##frontier_alt#9972_stored#10054 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_in_dense#9975, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d72a239ce6c94933b4a21487e2d7b1ba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v17
    end
end)

function kernel_d72a239ce6c94933b4a21487e2d7b1ba(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_d72a239ce6c94933b4a21487e2d7b1ba_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 43
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9958_stored#10016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#10046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9958_stored#9967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9954_alt#9988 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9954_in_dense#9991 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9958 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#10000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#10030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9963 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9954 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9972 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9975 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9958_stored#10016, ##G_T#9958_stored#10046, ##G_T#9958_stored#9967, ##frontier#9954_alt#9988, ##frontier#9954_in_dense#9991, #G_T#9958, #G_stored#10000, #G_stored#10030, #G_stored#9963, #frontier#9954, #frontier_alt#9972, #frontier_in_dense#9975, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f18047c5199b46baa43e152a7e53247c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                v17[] |= v0[v35,v34]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v17,v16
    end
end)

function kernel_f18047c5199b46baa43e152a7e53247c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_f18047c5199b46baa43e152a7e53247c_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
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
    local nS0, nG0, level, unvisited, _unvisited_nnz_count_9964, frontier, level_idx, nonempty, _init_arg_9955, _init_arg_9956, _frontier_9954, _G_T_9958, _G_stored_9963, __G_T_9958_stored_9967, _init_arg_9973, _init_arg_9974, _frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, _frontier_in_dense_9975, _init_arg_9989, _init_arg_9990, __frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, __frontier_9954_in_dense_9991, _G_stored_10000, __G_T_9958_stored_10016, _G_stored_10030, __G_T_9958_stored_10046, _unvisited_nnz_delta_10167, _frontier_stored_9959, _unvisited_size_9960, _frontier_stored_9961, _G_size_9962, _unvisited_stored_9965, __G_T_9958_size_9966, _frontier_size_9968, _push_pull_cost_9969, _push_pull_cost_9970, _push_pull_condition_9971, ___frontier_9954_alt_9988_size_9994, ___frontier_9954_alt_9988_size_9995, __frontier_alt_9972_size_9996, _unvisited_size_9997, __frontier_alt_9972_size_9998, _G_size_9999, _unvisited_size_10001, __frontier_9954_est_10002, __frontier_9954_use_dense_9993, ___frontier_9954_alt_9988_stored_10003, ___frontier_9954_alt_9988_stored_10004, ___frontier_9954_alt_9988_size_10005, ___frontier_9954_alt_9988_size_10006, __frontier_9954_to_sparse_10007, ___frontier_9954_alt_9988_size_10009, ___frontier_9954_alt_9988_size_10010, __frontier_alt_9972_size_10011, _unvisited_size_10012, __G_T_9958_size_10013, _unvisited_size_10014, __frontier_alt_9972_size_10015, __frontier_9954_est_10017, __frontier_9954_use_dense_10008, _short_circuit_10737, ___frontier_9954_alt_9988_stored_10018, ___frontier_9954_alt_9988_stored_10019, ___frontier_9954_alt_9988_size_10020, ___frontier_9954_alt_9988_size_10021, __frontier_9954_to_sparse_10022, _short_circuit_10791, _unvisited_nnz_delta_10224, ___frontier_9954_alt_9988_size_10024, ___frontier_9954_alt_9988_size_10025, _frontier_stored_10026, _unvisited_size_10027, _frontier_stored_10028, _G_size_10029, _unvisited_size_10031, __frontier_9954_est_10032, __frontier_9954_use_dense_10023, ___frontier_9954_alt_9988_stored_10033, ___frontier_9954_alt_9988_stored_10034, ___frontier_9954_alt_9988_size_10035, ___frontier_9954_alt_9988_size_10036, __frontier_9954_to_sparse_10037, ___frontier_9954_alt_9988_size_10039, ___frontier_9954_alt_9988_size_10040, _frontier_stored_10041, _unvisited_size_10042, __G_T_9958_size_10043, _unvisited_size_10044, _frontier_stored_10045, _frontier_size_10047, __frontier_9954_est_10048, __frontier_9954_use_dense_10038, _short_circuit_11461, ___frontier_9954_alt_9988_stored_10049, ___frontier_9954_alt_9988_stored_10050, ___frontier_9954_alt_9988_size_10051, ___frontier_9954_alt_9988_size_10052, __frontier_9954_to_sparse_10053, _short_circuit_11515, __frontier_alt_9972_size_9978, __frontier_alt_9972_size_9979, __frontier_9954_stored_9980, __frontier_9954_stored_9981, _frontier_est_9982, _frontier_use_dense_9977, __frontier_alt_9972_stored_9983, __frontier_alt_9972_stored_9984, __frontier_alt_9972_size_9985, __frontier_alt_9972_size_9986, _frontier_to_sparse_9987, __frontier_alt_9972_stored_10054
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    _unvisited_nnz_count_9964 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_9964 = glam_release!(_unvisited_nnz_count_9964, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_9964 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_9964, ) = kernel_8942d17a9a824601bcf154fd884b2e34(S, unvisited, G, level, frontier, level_idx, nonempty, _unvisited_nnz_count_9964, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_9955 = glam_size(frontier, 0)
    _init_arg_9956 = glam_size(frontier, 1)
    _frontier_9954 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9955[]) * Int(_init_arg_9956[]))), Int(_init_arg_9956[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_9955[]) + 1)), zeros(Bool, Int(_init_arg_9955[]) * Int(_init_arg_9956[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_9955[])))
    _init_arg_9955 = glam_release!(_init_arg_9955, glam_args)
    _init_arg_9956 = glam_release!(_init_arg_9956, glam_args)
    _G_T_9958 = glam_transpose(G, (1, 0,))
    _G_stored_9963 = glam_dimension_size(G, 1)
    __G_T_9958_stored_9967 = glam_dimension_size(_G_T_9958, 1)
    _init_arg_9973 = glam_size(frontier, 0)
    _init_arg_9974 = glam_size(frontier, 1)
    _frontier_alt_9972 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9973[]) * Int(_init_arg_9974[]))), Int(_init_arg_9974[])), Int(_init_arg_9973[])))
    _init_arg_9973 = glam_release!(_init_arg_9973, glam_args)
    _init_arg_9974 = glam_release!(_init_arg_9974, glam_args)
    __frontier_alt_9972_nnz_count_9976 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_9975 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_9958_stored_9967, _G_T_9958, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_in_dense_9975, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_c6a992f4c8634f5289576ea1a90327d9(__G_T_9958_stored_9967, _G_T_9958, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_9975)
    _init_arg_9989 = glam_size(_frontier_9954, 0)
    _init_arg_9990 = glam_size(_frontier_9954, 1)
    __frontier_9954_alt_9988 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9989[]) * Int(_init_arg_9990[]))), Int(_init_arg_9990[])), Int(_init_arg_9989[])))
    _init_arg_9989 = glam_release!(_init_arg_9989, glam_args)
    _init_arg_9990 = glam_release!(_init_arg_9990, glam_args)
    ___frontier_9954_alt_9988_nnz_count_9992 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_9954_in_dense_9991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_in_dense_9975, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_17c1050ce55b46d4851129175e1a3bdf(__G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_in_dense_9975, G, frontier, level, level_idx, nonempty, unvisited, __frontier_9954_in_dense_9991)
    _G_stored_10000 = glam_dimension_size(G, 1)
    __G_T_9958_stored_10016 = glam_dimension_size(_G_T_9958, 1)
    _G_stored_10030 = glam_dimension_size(G, 1)
    __G_T_9958_stored_10046 = glam_dimension_size(_G_T_9958, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_9954_in_dense_9991 = glam_release!(__frontier_9954_in_dense_9991, glam_args)
        if _frontier_in_dense_9975[]
            _frontier_in_dense_9975 = glam_release!(_frontier_in_dense_9975, glam_args)
            _unvisited_nnz_delta_10167 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_9964, ) = kernel_5135aa71e5a94ab7bcd0f1ed0bbfc5dd(level, _frontier_alt_9972, level_idx, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, G, frontier, _unvisited_nnz_count_9964, _unvisited_nnz_delta_10167, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_10167 = glam_release!(_unvisited_nnz_delta_10167, glam_args)
            _frontier_stored_9959 = glam_nnz(_frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, 0)
            _unvisited_size_9960 = glam_size(unvisited, 0)
            _frontier_stored_9961 = glam_nnz(_frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, 1)
            _G_size_9962 = glam_size(G, 0)
            _unvisited_stored_9965 = glam_nnz(unvisited, _unvisited_nnz_count_9964, 1)
            __G_T_9958_size_9966 = glam_size(_G_T_9958, 0)
            _frontier_size_9968 = glam_size(_frontier_alt_9972, 1)
            _push_pull_cost_9969 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_9970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_9971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _push_pull_condition_9971, G, frontier, level, level_idx, unvisited, ) = kernel_bdb4b30dfdb64c5fa0ba72547d329dd3(_frontier_stored_9959, _unvisited_size_9960, _frontier_stored_9961, _G_size_9962, _G_stored_9963, _unvisited_stored_9965, __G_T_9958_size_9966, __G_T_9958_stored_9967, _frontier_size_9968, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _push_pull_cost_9969, _push_pull_cost_9970, _push_pull_condition_9971)
            __G_T_9958_size_9966 = glam_release!(__G_T_9958_size_9966, glam_args)
            _G_size_9962 = glam_release!(_G_size_9962, glam_args)
            _frontier_size_9968 = glam_release!(_frontier_size_9968, glam_args)
            _frontier_stored_9959 = glam_release!(_frontier_stored_9959, glam_args)
            _frontier_stored_9961 = glam_release!(_frontier_stored_9961, glam_args)
            _push_pull_cost_9969 = glam_release!(_push_pull_cost_9969, glam_args)
            _push_pull_cost_9970 = glam_release!(_push_pull_cost_9970, glam_args)
            _unvisited_size_9960 = glam_release!(_unvisited_size_9960, glam_args)
            _unvisited_stored_9965 = glam_release!(_unvisited_stored_9965, glam_args)
            if _push_pull_condition_9971[]
                _push_pull_condition_9971 = glam_release!(_push_pull_condition_9971, glam_args)
                ___frontier_9954_alt_9988_size_9994 = glam_size(__frontier_9954_alt_9988, 0)
                ___frontier_9954_alt_9988_size_9995 = glam_size(__frontier_9954_alt_9988, 1)
                __frontier_alt_9972_size_9996 = glam_size(_frontier_alt_9972, 0)
                _unvisited_size_9997 = glam_size(unvisited, 0)
                __frontier_alt_9972_size_9998 = glam_size(_frontier_alt_9972, 1)
                _G_size_9999 = glam_size(G, 0)
                _unvisited_size_10001 = glam_size(unvisited, 1)
                __frontier_9954_est_10002 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9954_use_dense_9993 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_9993, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_33b81bb4169e4a9a92d958f3112bdc1c(__frontier_alt_9972_size_9996, _unvisited_size_9997, __frontier_alt_9972_size_9998, _G_size_9999, _G_stored_10000, _unvisited_size_10001, ___frontier_9954_alt_9988_size_9994, ___frontier_9954_alt_9988_size_9995, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_est_10002, __frontier_9954_use_dense_9993)
                ___frontier_9954_alt_9988_size_9994 = glam_release!(___frontier_9954_alt_9988_size_9994, glam_args)
                ___frontier_9954_alt_9988_size_9995 = glam_release!(___frontier_9954_alt_9988_size_9995, glam_args)
                __frontier_9954_est_10002 = glam_release!(__frontier_9954_est_10002, glam_args)
                __frontier_alt_9972_size_9996 = glam_release!(__frontier_alt_9972_size_9996, glam_args)
                __frontier_alt_9972_size_9998 = glam_release!(__frontier_alt_9972_size_9998, glam_args)
                _G_size_9999 = glam_release!(_G_size_9999, glam_args)
                _unvisited_size_10001 = glam_release!(_unvisited_size_10001, glam_args)
                _unvisited_size_9997 = glam_release!(_unvisited_size_9997, glam_args)
                if __frontier_9954_use_dense_9993[]
                    ___frontier_9954_alt_9988_nnz_count_9992 = glam_release!(___frontier_9954_alt_9988_nnz_count_9992, glam_args)
                    __frontier_9954_alt_9988 = glam_release!(__frontier_9954_alt_9988, glam_args)
                    __frontier_9954_alt_9988 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_9972, 0), finch_size(G, 1), ))
                    ___frontier_9954_alt_9988_nnz_count_9992 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ___frontier_9954_alt_9988_nnz_count_9992, ) = kernel_6c9a894abb1148f88559ed66b48006a7(_frontier_alt_9972, G, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, frontier, level, level_idx, __frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, finch_size(_frontier_alt_9972, 0), finch_size(_frontier_alt_9972, 1), finch_size(G, 1))
                    __frontier_9954_use_dense_9993 = glam_release!(__frontier_9954_use_dense_9993, glam_args)
                    ___frontier_9954_alt_9988_stored_10003 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 0)
                    ___frontier_9954_alt_9988_stored_10004 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 1)
                    ___frontier_9954_alt_9988_size_10005 = glam_size(__frontier_9954_alt_9988, 0)
                    ___frontier_9954_alt_9988_size_10006 = glam_size(__frontier_9954_alt_9988, 1)
                    __frontier_9954_use_dense_9993 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9954_to_sparse_10007 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_to_sparse_10007, __frontier_9954_use_dense_9993, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_5eb4469ae9f040e08cd8d131653a6001(___frontier_9954_alt_9988_stored_10003, ___frontier_9954_alt_9988_stored_10004, ___frontier_9954_alt_9988_size_10005, ___frontier_9954_alt_9988_size_10006, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_use_dense_9993, __frontier_9954_to_sparse_10007)
                    ___frontier_9954_alt_9988_size_10005 = glam_release!(___frontier_9954_alt_9988_size_10005, glam_args)
                    ___frontier_9954_alt_9988_size_10006 = glam_release!(___frontier_9954_alt_9988_size_10006, glam_args)
                    ___frontier_9954_alt_9988_stored_10003 = glam_release!(___frontier_9954_alt_9988_stored_10003, glam_args)
                    ___frontier_9954_alt_9988_stored_10004 = glam_release!(___frontier_9954_alt_9988_stored_10004, glam_args)
                    if __frontier_9954_to_sparse_10007[]
                        __frontier_9954_to_sparse_10007 = glam_release!(__frontier_9954_to_sparse_10007, glam_args)
                        _frontier_9954 = glam_release!(_frontier_9954, glam_args)
                        _frontier_9954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1), ))
                        (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_9993, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_509350e1ae224df4a8c2e5d1d25d0789(__frontier_9954_alt_9988, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_use_dense_9993, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _frontier_9954, finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1))
                    else
                        __frontier_9954_to_sparse_10007 = glam_release!(__frontier_9954_to_sparse_10007, glam_args)
                    end
                else
                    _frontier_9954 = glam_release!(_frontier_9954, glam_args)
                    _frontier_9954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_9972, 0), finch_size(G, 1), ))
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_9993, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_a31380fb516841af908df9b0f3d685c4(_frontier_alt_9972, G, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_9993, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, frontier, level, level_idx, _frontier_9954, finch_size(_frontier_alt_9972, 0), finch_size(_frontier_alt_9972, 1), finch_size(G, 1))
                end
                __frontier_9954_in_dense_9991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_b24631e281294d51b7470bb2c5f72c17(__frontier_9954_use_dense_9993, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_in_dense_9991)
                __frontier_9954_use_dense_9993 = glam_release!(__frontier_9954_use_dense_9993, glam_args)
            else
                _push_pull_condition_9971 = glam_release!(_push_pull_condition_9971, glam_args)
                ___frontier_9954_alt_9988_size_10009 = glam_size(__frontier_9954_alt_9988, 0)
                ___frontier_9954_alt_9988_size_10010 = glam_size(__frontier_9954_alt_9988, 1)
                __frontier_alt_9972_size_10011 = glam_size(_frontier_alt_9972, 0)
                _unvisited_size_10012 = glam_size(unvisited, 0)
                __G_T_9958_size_10013 = glam_size(_G_T_9958, 0)
                _unvisited_size_10014 = glam_size(unvisited, 1)
                __frontier_alt_9972_size_10015 = glam_size(_frontier_alt_9972, 1)
                __frontier_9954_est_10017 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9954_use_dense_10008 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10008, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_f6b6a49c55d74c43a2d0377feb7a14cd(__frontier_alt_9972_size_10011, _unvisited_size_10012, __G_T_9958_size_10013, _unvisited_size_10014, __frontier_alt_9972_size_10015, __G_T_9958_stored_10016, ___frontier_9954_alt_9988_size_10009, ___frontier_9954_alt_9988_size_10010, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_est_10017, __frontier_9954_use_dense_10008)
                ___frontier_9954_alt_9988_size_10009 = glam_release!(___frontier_9954_alt_9988_size_10009, glam_args)
                ___frontier_9954_alt_9988_size_10010 = glam_release!(___frontier_9954_alt_9988_size_10010, glam_args)
                __G_T_9958_size_10013 = glam_release!(__G_T_9958_size_10013, glam_args)
                __frontier_9954_est_10017 = glam_release!(__frontier_9954_est_10017, glam_args)
                __frontier_alt_9972_size_10011 = glam_release!(__frontier_alt_9972_size_10011, glam_args)
                __frontier_alt_9972_size_10015 = glam_release!(__frontier_alt_9972_size_10015, glam_args)
                _unvisited_size_10012 = glam_release!(_unvisited_size_10012, glam_args)
                _unvisited_size_10014 = glam_release!(_unvisited_size_10014, glam_args)
                if __frontier_9954_use_dense_10008[]
                    ___frontier_9954_alt_9988_nnz_count_9992 = glam_release!(___frontier_9954_alt_9988_nnz_count_9992, glam_args)
                    __frontier_9954_alt_9988 = glam_release!(__frontier_9954_alt_9988, glam_args)
                    __frontier_9954_alt_9988 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_9972, 0), finch_size(_G_T_9958, 0), ))
                    ___frontier_9954_alt_9988_nnz_count_9992 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_10737 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ___frontier_9954_alt_9988_nnz_count_9992, ) = kernel_00f6283cf3594289a2d58558fa612c4b(_frontier_alt_9972, _G_T_9958, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, G, frontier, level, level_idx, __frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, _short_circuit_10737, finch_size(_frontier_alt_9972, 0), finch_size(_frontier_alt_9972, 1), finch_size(_G_T_9958, 0))
                    __frontier_9954_use_dense_10008 = glam_release!(__frontier_9954_use_dense_10008, glam_args)
                    _short_circuit_10737 = glam_release!(_short_circuit_10737, glam_args)
                    ___frontier_9954_alt_9988_stored_10018 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 0)
                    ___frontier_9954_alt_9988_stored_10019 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 1)
                    ___frontier_9954_alt_9988_size_10020 = glam_size(__frontier_9954_alt_9988, 0)
                    ___frontier_9954_alt_9988_size_10021 = glam_size(__frontier_9954_alt_9988, 1)
                    __frontier_9954_use_dense_10008 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9954_to_sparse_10022 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_to_sparse_10022, __frontier_9954_use_dense_10008, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_5eb4469ae9f040e08cd8d131653a6001(___frontier_9954_alt_9988_stored_10018, ___frontier_9954_alt_9988_stored_10019, ___frontier_9954_alt_9988_size_10020, ___frontier_9954_alt_9988_size_10021, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_use_dense_10008, __frontier_9954_to_sparse_10022)
                    ___frontier_9954_alt_9988_size_10020 = glam_release!(___frontier_9954_alt_9988_size_10020, glam_args)
                    ___frontier_9954_alt_9988_size_10021 = glam_release!(___frontier_9954_alt_9988_size_10021, glam_args)
                    ___frontier_9954_alt_9988_stored_10018 = glam_release!(___frontier_9954_alt_9988_stored_10018, glam_args)
                    ___frontier_9954_alt_9988_stored_10019 = glam_release!(___frontier_9954_alt_9988_stored_10019, glam_args)
                    if __frontier_9954_to_sparse_10022[]
                        __frontier_9954_to_sparse_10022 = glam_release!(__frontier_9954_to_sparse_10022, glam_args)
                        _frontier_9954 = glam_release!(_frontier_9954, glam_args)
                        _frontier_9954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1), ))
                        (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10008, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_509350e1ae224df4a8c2e5d1d25d0789(__frontier_9954_alt_9988, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_use_dense_10008, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _frontier_9954, finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1))
                    else
                        __frontier_9954_to_sparse_10022 = glam_release!(__frontier_9954_to_sparse_10022, glam_args)
                    end
                else
                    _frontier_9954 = glam_release!(_frontier_9954, glam_args)
                    _frontier_9954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_9972, 0), finch_size(_G_T_9958, 0), ))
                    _short_circuit_10791 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10008, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_71ed997850434d6a8c439b9cfeaf488b(_frontier_alt_9972, _G_T_9958, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10008, _G_stored_10000, _G_stored_10030, _G_stored_9963, G, frontier, level, level_idx, _frontier_9954, _short_circuit_10791, finch_size(_frontier_alt_9972, 0), finch_size(_frontier_alt_9972, 1), finch_size(_G_T_9958, 0))
                    _short_circuit_10791 = glam_release!(_short_circuit_10791, glam_args)
                end
                __frontier_9954_in_dense_9991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_b24631e281294d51b7470bb2c5f72c17(__frontier_9954_use_dense_10008, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_in_dense_9991)
                __frontier_9954_use_dense_10008 = glam_release!(__frontier_9954_use_dense_10008, glam_args)
            end
        else
            _frontier_in_dense_9975 = glam_release!(_frontier_in_dense_9975, glam_args)
            _unvisited_nnz_delta_10224 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_9964, ) = kernel_ca21e3a3e51040cea30d26b53d332a38(level, frontier, level_idx, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, _unvisited_nnz_count_9964, _unvisited_nnz_delta_10224, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_10224 = glam_release!(_unvisited_nnz_delta_10224, glam_args)
            _frontier_stored_9959 = glam_dimension_size(frontier, 0)
            _unvisited_size_9960 = glam_size(unvisited, 0)
            _frontier_stored_9961 = glam_dimension_size(frontier, 1)
            _G_size_9962 = glam_size(G, 0)
            _unvisited_stored_9965 = glam_nnz(unvisited, _unvisited_nnz_count_9964, 1)
            __G_T_9958_size_9966 = glam_size(_G_T_9958, 0)
            _frontier_size_9968 = glam_size(frontier, 1)
            _push_pull_cost_9969 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_9970 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_9971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _push_pull_condition_9971, G, frontier, level, level_idx, unvisited, ) = kernel_bdb4b30dfdb64c5fa0ba72547d329dd3(_frontier_stored_9959, _unvisited_size_9960, _frontier_stored_9961, _G_size_9962, _G_stored_9963, _unvisited_stored_9965, __G_T_9958_size_9966, __G_T_9958_stored_9967, _frontier_size_9968, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _push_pull_cost_9969, _push_pull_cost_9970, _push_pull_condition_9971)
            __G_T_9958_size_9966 = glam_release!(__G_T_9958_size_9966, glam_args)
            _G_size_9962 = glam_release!(_G_size_9962, glam_args)
            _frontier_size_9968 = glam_release!(_frontier_size_9968, glam_args)
            _frontier_stored_9959 = glam_release!(_frontier_stored_9959, glam_args)
            _frontier_stored_9961 = glam_release!(_frontier_stored_9961, glam_args)
            _push_pull_cost_9969 = glam_release!(_push_pull_cost_9969, glam_args)
            _push_pull_cost_9970 = glam_release!(_push_pull_cost_9970, glam_args)
            _unvisited_size_9960 = glam_release!(_unvisited_size_9960, glam_args)
            _unvisited_stored_9965 = glam_release!(_unvisited_stored_9965, glam_args)
            if _push_pull_condition_9971[]
                _push_pull_condition_9971 = glam_release!(_push_pull_condition_9971, glam_args)
                ___frontier_9954_alt_9988_size_10024 = glam_size(__frontier_9954_alt_9988, 0)
                ___frontier_9954_alt_9988_size_10025 = glam_size(__frontier_9954_alt_9988, 1)
                _frontier_stored_10026 = glam_dimension_size(frontier, 0)
                _unvisited_size_10027 = glam_size(unvisited, 0)
                _frontier_stored_10028 = glam_dimension_size(frontier, 1)
                _G_size_10029 = glam_size(G, 0)
                _unvisited_size_10031 = glam_size(unvisited, 1)
                __frontier_9954_est_10032 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9954_use_dense_10023 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10023, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_db386a1afc214a1c98723ca4ec8b6e22(_frontier_stored_10026, _unvisited_size_10027, _frontier_stored_10028, _G_size_10029, _G_stored_10030, _unvisited_size_10031, ___frontier_9954_alt_9988_size_10024, ___frontier_9954_alt_9988_size_10025, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_est_10032, __frontier_9954_use_dense_10023)
                ___frontier_9954_alt_9988_size_10024 = glam_release!(___frontier_9954_alt_9988_size_10024, glam_args)
                ___frontier_9954_alt_9988_size_10025 = glam_release!(___frontier_9954_alt_9988_size_10025, glam_args)
                __frontier_9954_est_10032 = glam_release!(__frontier_9954_est_10032, glam_args)
                _G_size_10029 = glam_release!(_G_size_10029, glam_args)
                _frontier_stored_10026 = glam_release!(_frontier_stored_10026, glam_args)
                _frontier_stored_10028 = glam_release!(_frontier_stored_10028, glam_args)
                _unvisited_size_10027 = glam_release!(_unvisited_size_10027, glam_args)
                _unvisited_size_10031 = glam_release!(_unvisited_size_10031, glam_args)
                if __frontier_9954_use_dense_10023[]
                    ___frontier_9954_alt_9988_nnz_count_9992 = glam_release!(___frontier_9954_alt_9988_nnz_count_9992, glam_args)
                    __frontier_9954_alt_9988 = glam_release!(__frontier_9954_alt_9988, glam_args)
                    __frontier_9954_alt_9988 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_9954_alt_9988_nnz_count_9992 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ___frontier_9954_alt_9988_nnz_count_9992, ) = kernel_0a4ae337cd8545e39a0e38848c5749f2(frontier, G, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, level, level_idx, __frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_9954_use_dense_10023 = glam_release!(__frontier_9954_use_dense_10023, glam_args)
                    ___frontier_9954_alt_9988_stored_10033 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 0)
                    ___frontier_9954_alt_9988_stored_10034 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 1)
                    ___frontier_9954_alt_9988_size_10035 = glam_size(__frontier_9954_alt_9988, 0)
                    ___frontier_9954_alt_9988_size_10036 = glam_size(__frontier_9954_alt_9988, 1)
                    __frontier_9954_use_dense_10023 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9954_to_sparse_10037 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_to_sparse_10037, __frontier_9954_use_dense_10023, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_5eb4469ae9f040e08cd8d131653a6001(___frontier_9954_alt_9988_stored_10033, ___frontier_9954_alt_9988_stored_10034, ___frontier_9954_alt_9988_size_10035, ___frontier_9954_alt_9988_size_10036, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_use_dense_10023, __frontier_9954_to_sparse_10037)
                    ___frontier_9954_alt_9988_size_10035 = glam_release!(___frontier_9954_alt_9988_size_10035, glam_args)
                    ___frontier_9954_alt_9988_size_10036 = glam_release!(___frontier_9954_alt_9988_size_10036, glam_args)
                    ___frontier_9954_alt_9988_stored_10033 = glam_release!(___frontier_9954_alt_9988_stored_10033, glam_args)
                    ___frontier_9954_alt_9988_stored_10034 = glam_release!(___frontier_9954_alt_9988_stored_10034, glam_args)
                    if __frontier_9954_to_sparse_10037[]
                        __frontier_9954_to_sparse_10037 = glam_release!(__frontier_9954_to_sparse_10037, glam_args)
                        _frontier_9954 = glam_release!(_frontier_9954, glam_args)
                        _frontier_9954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1), ))
                        (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10023, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_509350e1ae224df4a8c2e5d1d25d0789(__frontier_9954_alt_9988, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_use_dense_10023, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _frontier_9954, finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1))
                    else
                        __frontier_9954_to_sparse_10037 = glam_release!(__frontier_9954_to_sparse_10037, glam_args)
                    end
                else
                    _frontier_9954 = glam_release!(_frontier_9954, glam_args)
                    _frontier_9954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10023, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_cea547d355ce4ff8a67ffc6f9e3cef08(frontier, G, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10023, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_alt_9972, level, level_idx, _frontier_9954, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_9954_in_dense_9991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_b24631e281294d51b7470bb2c5f72c17(__frontier_9954_use_dense_10023, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_in_dense_9991)
                __frontier_9954_use_dense_10023 = glam_release!(__frontier_9954_use_dense_10023, glam_args)
            else
                _push_pull_condition_9971 = glam_release!(_push_pull_condition_9971, glam_args)
                ___frontier_9954_alt_9988_size_10039 = glam_size(__frontier_9954_alt_9988, 0)
                ___frontier_9954_alt_9988_size_10040 = glam_size(__frontier_9954_alt_9988, 1)
                _frontier_stored_10041 = glam_dimension_size(frontier, 0)
                _unvisited_size_10042 = glam_size(unvisited, 0)
                __G_T_9958_size_10043 = glam_size(_G_T_9958, 0)
                _unvisited_size_10044 = glam_size(unvisited, 1)
                _frontier_stored_10045 = glam_dimension_size(frontier, 1)
                _frontier_size_10047 = glam_size(frontier, 1)
                __frontier_9954_est_10048 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9954_use_dense_10038 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10038, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_6f7deb7610764bc59f68e6cd92fd1ea2(_frontier_stored_10041, _unvisited_size_10042, __G_T_9958_size_10043, _unvisited_size_10044, _frontier_stored_10045, __G_T_9958_stored_10046, _frontier_size_10047, ___frontier_9954_alt_9988_size_10039, ___frontier_9954_alt_9988_size_10040, __G_T_9958_stored_10016, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_est_10048, __frontier_9954_use_dense_10038)
                ___frontier_9954_alt_9988_size_10039 = glam_release!(___frontier_9954_alt_9988_size_10039, glam_args)
                ___frontier_9954_alt_9988_size_10040 = glam_release!(___frontier_9954_alt_9988_size_10040, glam_args)
                __G_T_9958_size_10043 = glam_release!(__G_T_9958_size_10043, glam_args)
                __frontier_9954_est_10048 = glam_release!(__frontier_9954_est_10048, glam_args)
                _frontier_size_10047 = glam_release!(_frontier_size_10047, glam_args)
                _frontier_stored_10041 = glam_release!(_frontier_stored_10041, glam_args)
                _frontier_stored_10045 = glam_release!(_frontier_stored_10045, glam_args)
                _unvisited_size_10042 = glam_release!(_unvisited_size_10042, glam_args)
                _unvisited_size_10044 = glam_release!(_unvisited_size_10044, glam_args)
                if __frontier_9954_use_dense_10038[]
                    ___frontier_9954_alt_9988_nnz_count_9992 = glam_release!(___frontier_9954_alt_9988_nnz_count_9992, glam_args)
                    __frontier_9954_alt_9988 = glam_release!(__frontier_9954_alt_9988, glam_args)
                    __frontier_9954_alt_9988 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_9958, 0), ))
                    ___frontier_9954_alt_9988_nnz_count_9992 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_11461 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ___frontier_9954_alt_9988_nnz_count_9992, ) = kernel_ba5085ccb95040caaa0e9d0f33dd1dbf(frontier, _G_T_9958, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, level, level_idx, __frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, _short_circuit_11461, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_9958, 0))
                    __frontier_9954_use_dense_10038 = glam_release!(__frontier_9954_use_dense_10038, glam_args)
                    _short_circuit_11461 = glam_release!(_short_circuit_11461, glam_args)
                    ___frontier_9954_alt_9988_stored_10049 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 0)
                    ___frontier_9954_alt_9988_stored_10050 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 1)
                    ___frontier_9954_alt_9988_size_10051 = glam_size(__frontier_9954_alt_9988, 0)
                    ___frontier_9954_alt_9988_size_10052 = glam_size(__frontier_9954_alt_9988, 1)
                    __frontier_9954_use_dense_10038 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9954_to_sparse_10053 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_to_sparse_10053, __frontier_9954_use_dense_10038, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_5eb4469ae9f040e08cd8d131653a6001(___frontier_9954_alt_9988_stored_10049, ___frontier_9954_alt_9988_stored_10050, ___frontier_9954_alt_9988_size_10051, ___frontier_9954_alt_9988_size_10052, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_use_dense_10038, __frontier_9954_to_sparse_10053)
                    ___frontier_9954_alt_9988_size_10051 = glam_release!(___frontier_9954_alt_9988_size_10051, glam_args)
                    ___frontier_9954_alt_9988_size_10052 = glam_release!(___frontier_9954_alt_9988_size_10052, glam_args)
                    ___frontier_9954_alt_9988_stored_10049 = glam_release!(___frontier_9954_alt_9988_stored_10049, glam_args)
                    ___frontier_9954_alt_9988_stored_10050 = glam_release!(___frontier_9954_alt_9988_stored_10050, glam_args)
                    if __frontier_9954_to_sparse_10053[]
                        __frontier_9954_to_sparse_10053 = glam_release!(__frontier_9954_to_sparse_10053, glam_args)
                        _frontier_9954 = glam_release!(_frontier_9954, glam_args)
                        _frontier_9954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1), ))
                        (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10038, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_509350e1ae224df4a8c2e5d1d25d0789(__frontier_9954_alt_9988, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_use_dense_10038, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _frontier_9954, finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1))
                    else
                        __frontier_9954_to_sparse_10053 = glam_release!(__frontier_9954_to_sparse_10053, glam_args)
                    end
                else
                    _frontier_9954 = glam_release!(_frontier_9954, glam_args)
                    _frontier_9954 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_9958, 0), ))
                    _short_circuit_11515 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10038, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_93acb8b7957a424fab12c7b061726bbe(frontier, _G_T_9958, unvisited, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_use_dense_10038, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_alt_9972, G, level, level_idx, _frontier_9954, _short_circuit_11515, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_9958, 0))
                    _short_circuit_11515 = glam_release!(_short_circuit_11515, glam_args)
                end
                __frontier_9954_in_dense_9991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, ) = kernel_b24631e281294d51b7470bb2c5f72c17(__frontier_9954_use_dense_10038, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_9954_in_dense_9991)
                __frontier_9954_use_dense_10038 = glam_release!(__frontier_9954_use_dense_10038, glam_args)
            end
        end
        __frontier_alt_9972_size_9978 = glam_size(_frontier_alt_9972, 0)
        __frontier_alt_9972_size_9979 = glam_size(_frontier_alt_9972, 1)
        if __frontier_9954_in_dense_9991[]
            __frontier_9954_stored_9980 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 0)
            __frontier_9954_stored_9981 = glam_nnz(__frontier_9954_alt_9988, ___frontier_9954_alt_9988_nnz_count_9992, 1)
            _frontier_est_9982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_9977 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_6c90252db4494885abf7187ce7bb930b(__frontier_9954_stored_9980, __frontier_9954_stored_9981, __frontier_alt_9972_size_9978, __frontier_alt_9972_size_9979, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _frontier_est_9982, _frontier_use_dense_9977)
            __frontier_9954_stored_9980 = glam_release!(__frontier_9954_stored_9980, glam_args)
            __frontier_9954_stored_9981 = glam_release!(__frontier_9954_stored_9981, glam_args)
            __frontier_alt_9972_size_9978 = glam_release!(__frontier_alt_9972_size_9978, glam_args)
            __frontier_alt_9972_size_9979 = glam_release!(__frontier_alt_9972_size_9979, glam_args)
            _frontier_est_9982 = glam_release!(_frontier_est_9982, glam_args)
            if _frontier_use_dense_9977[]
                __frontier_alt_9972_nnz_count_9976 = glam_release!(__frontier_alt_9972_nnz_count_9976, glam_args)
                _frontier_alt_9972 = glam_release!(_frontier_alt_9972, glam_args)
                _frontier_alt_9972 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1), ))
                __frontier_alt_9972_nnz_count_9976 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_alt_9972_nnz_count_9976, ) = kernel_a4598c0864ee40e8898adc851c057627(__frontier_9954_alt_9988, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, G, frontier, level, level_idx, unvisited, _frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1))
                _frontier_use_dense_9977 = glam_release!(_frontier_use_dense_9977, glam_args)
                __frontier_alt_9972_stored_9983 = glam_nnz(_frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, 0)
                __frontier_alt_9972_stored_9984 = glam_nnz(_frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, 1)
                __frontier_alt_9972_size_9985 = glam_size(_frontier_alt_9972, 0)
                __frontier_alt_9972_size_9986 = glam_size(_frontier_alt_9972, 1)
                _frontier_use_dense_9977 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_9987 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_to_sparse_9987, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_0c587449158249f1b9fb17e840f9d168(__frontier_alt_9972_stored_9983, __frontier_alt_9972_stored_9984, __frontier_alt_9972_size_9985, __frontier_alt_9972_size_9986, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _frontier_use_dense_9977, _frontier_to_sparse_9987)
                __frontier_alt_9972_size_9985 = glam_release!(__frontier_alt_9972_size_9985, glam_args)
                __frontier_alt_9972_size_9986 = glam_release!(__frontier_alt_9972_size_9986, glam_args)
                __frontier_alt_9972_stored_9983 = glam_release!(__frontier_alt_9972_stored_9983, glam_args)
                __frontier_alt_9972_stored_9984 = glam_release!(__frontier_alt_9972_stored_9984, glam_args)
                if _frontier_to_sparse_9987[]
                    _frontier_to_sparse_9987 = glam_release!(_frontier_to_sparse_9987, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1), ))
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_77500ec9b9984fd2afe3f9f99223d272(__frontier_9954_alt_9988, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_use_dense_9977, G, level, level_idx, unvisited, frontier, finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1))
                else
                    _frontier_to_sparse_9987 = glam_release!(_frontier_to_sparse_9987, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1), ))
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_77500ec9b9984fd2afe3f9f99223d272(__frontier_9954_alt_9988, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_use_dense_9977, G, level, level_idx, unvisited, frontier, finch_size(__frontier_9954_alt_9988, 0), finch_size(__frontier_9954_alt_9988, 1))
            end
        else
            __frontier_9954_stored_9980 = glam_dimension_size(_frontier_9954, 0)
            __frontier_9954_stored_9981 = glam_dimension_size(_frontier_9954, 1)
            _frontier_est_9982 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_9977 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_6c90252db4494885abf7187ce7bb930b(__frontier_9954_stored_9980, __frontier_9954_stored_9981, __frontier_alt_9972_size_9978, __frontier_alt_9972_size_9979, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _frontier_est_9982, _frontier_use_dense_9977)
            __frontier_9954_stored_9980 = glam_release!(__frontier_9954_stored_9980, glam_args)
            __frontier_9954_stored_9981 = glam_release!(__frontier_9954_stored_9981, glam_args)
            __frontier_alt_9972_size_9978 = glam_release!(__frontier_alt_9972_size_9978, glam_args)
            __frontier_alt_9972_size_9979 = glam_release!(__frontier_alt_9972_size_9979, glam_args)
            _frontier_est_9982 = glam_release!(_frontier_est_9982, glam_args)
            if _frontier_use_dense_9977[]
                __frontier_alt_9972_nnz_count_9976 = glam_release!(__frontier_alt_9972_nnz_count_9976, glam_args)
                _frontier_alt_9972 = glam_release!(_frontier_alt_9972, glam_args)
                _frontier_alt_9972 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_9954, 0), finch_size(_frontier_9954, 1), ))
                __frontier_alt_9972_nnz_count_9976 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, __frontier_alt_9972_nnz_count_9976, ) = kernel_822dc899d7c649ef94482d47f91b2be1(_frontier_9954, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, G, frontier, level, level_idx, unvisited, _frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, finch_size(_frontier_9954, 0), finch_size(_frontier_9954, 1))
                _frontier_use_dense_9977 = glam_release!(_frontier_use_dense_9977, glam_args)
                __frontier_alt_9972_stored_9983 = glam_nnz(_frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, 0)
                __frontier_alt_9972_stored_9984 = glam_nnz(_frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, 1)
                __frontier_alt_9972_size_9985 = glam_size(_frontier_alt_9972, 0)
                __frontier_alt_9972_size_9986 = glam_size(_frontier_alt_9972, 1)
                _frontier_use_dense_9977 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_9987 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_to_sparse_9987, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_0c587449158249f1b9fb17e840f9d168(__frontier_alt_9972_stored_9983, __frontier_alt_9972_stored_9984, __frontier_alt_9972_size_9985, __frontier_alt_9972_size_9986, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, level_idx, unvisited, _frontier_use_dense_9977, _frontier_to_sparse_9987)
                __frontier_alt_9972_size_9985 = glam_release!(__frontier_alt_9972_size_9985, glam_args)
                __frontier_alt_9972_size_9986 = glam_release!(__frontier_alt_9972_size_9986, glam_args)
                __frontier_alt_9972_stored_9983 = glam_release!(__frontier_alt_9972_stored_9983, glam_args)
                __frontier_alt_9972_stored_9984 = glam_release!(__frontier_alt_9972_stored_9984, glam_args)
                if _frontier_to_sparse_9987[]
                    _frontier_to_sparse_9987 = glam_release!(_frontier_to_sparse_9987, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_9972, 0), finch_size(_frontier_alt_9972, 1), ))
                    (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_d9f3bced857c4c2fadcc3442bc8f92d6(_frontier_alt_9972, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_use_dense_9977, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_9972, 0), finch_size(_frontier_alt_9972, 1))
                else
                    _frontier_to_sparse_9987 = glam_release!(_frontier_to_sparse_9987, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_9954, 0), finch_size(_frontier_9954, 1), ))
                (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_87743530e9ed48ecac40d6dffd7bafee(_frontier_9954, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_alt_9972, _frontier_use_dense_9977, G, level, level_idx, unvisited, frontier, finch_size(_frontier_9954, 0), finch_size(_frontier_9954, 1))
            end
        end
        _frontier_in_dense_9975 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_in_dense_9975, _frontier_use_dense_9977, G, frontier, level, level_idx, unvisited, ) = kernel_5a9ba300b70f48d28b9bf7be15ec1e8c(_frontier_use_dense_9977, level_idx, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, G, frontier, level, unvisited, _frontier_in_dense_9975)
        if _frontier_use_dense_9977[]
            _frontier_use_dense_9977 = glam_release!(_frontier_use_dense_9977, glam_args)
            __frontier_alt_9972_stored_10054 = glam_nnz(_frontier_alt_9972, __frontier_alt_9972_nnz_count_9976, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_in_dense_9975, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_d72a239ce6c94933b4a21487e2d7b1ba(__frontier_alt_9972_stored_10054, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_in_dense_9975, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_9972_stored_10054 = glam_release!(__frontier_alt_9972_stored_10054, glam_args)
        else
            _frontier_use_dense_9977 = glam_release!(_frontier_use_dense_9977, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_in_dense_9975, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_f18047c5199b46baa43e152a7e53247c(frontier, __G_T_9958_stored_10016, __G_T_9958_stored_10046, __G_T_9958_stored_9967, __frontier_9954_alt_9988, __frontier_9954_in_dense_9991, _G_T_9958, _G_stored_10000, _G_stored_10030, _G_stored_9963, _frontier_9954, _frontier_alt_9972, _frontier_in_dense_9975, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_9954_alt_9988_nnz_count_9992 = glam_release!(___frontier_9954_alt_9988_nnz_count_9992, glam_args)
    __G_T_9958_stored_10016 = glam_release!(__G_T_9958_stored_10016, glam_args)
    __G_T_9958_stored_10046 = glam_release!(__G_T_9958_stored_10046, glam_args)
    __G_T_9958_stored_9967 = glam_release!(__G_T_9958_stored_9967, glam_args)
    __frontier_9954_alt_9988 = glam_release!(__frontier_9954_alt_9988, glam_args)
    __frontier_alt_9972_nnz_count_9976 = glam_release!(__frontier_alt_9972_nnz_count_9976, glam_args)
    _G_T_9958 = glam_release!(_G_T_9958, glam_args)
    _G_stored_10000 = glam_release!(_G_stored_10000, glam_args)
    _G_stored_10030 = glam_release!(_G_stored_10030, glam_args)
    _G_stored_9963 = glam_release!(_G_stored_9963, glam_args)
    _frontier_9954 = glam_release!(_frontier_9954, glam_args)
    _frontier_alt_9972 = glam_release!(_frontier_alt_9972, glam_args)
    _unvisited_nnz_count_9964 = glam_release!(_unvisited_nnz_count_9964, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_9975[]
        _frontier_in_dense_9975 = glam_release!(_frontier_in_dense_9975, glam_args)
    else
        _frontier_in_dense_9975 = glam_release!(_frontier_in_dense_9975, glam_args)
    end
    if __frontier_9954_in_dense_9991[]
        __frontier_9954_in_dense_9991 = glam_release!(__frontier_9954_in_dense_9991, glam_args)
    else
        __frontier_9954_in_dense_9991 = glam_release!(__frontier_9954_in_dense_9991, glam_args)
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
