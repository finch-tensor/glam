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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#9823 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: G, frontier, level, level_idx, nonempty, unvisited, #unvisited_nnz_count#9823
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
    Finch.@finch_kernel function kernel_5923c0dc1366467590108b27f1cad0dd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_5923c0dc1366467590108b27f1cad0dd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_5923c0dc1366467590108b27f1cad0dd_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 1
# arguments: ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9834 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, #G_T#9817, #G_stored#9822, #frontier#9810, #frontier_alt#9831, #frontier_in_dense#9834, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_7a513e001a4e46fa9952ab234808cc78_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11[] := false
        return v0,v1,v2,v3,v4,v11,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_7a513e001a4e46fa9952ab234808cc78(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7a513e001a4e46fa9952ab234808cc78_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 2
# arguments: ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9834 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #frontier#9810, #frontier_alt#9831, #frontier_in_dense#9834, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_ae92887b8df446c98189b4e875ef0e2a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_ae92887b8df446c98189b4e875ef0e2a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_ae92887b8df446c98189b4e875ef0e2a_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#9823 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10031 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#9823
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
    Finch.@finch_kernel function kernel_78ed469c74344b6c9818d71a0a0fafad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_78ed469c74344b6c9818d71a0a0fafad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_78ed469c74344b6c9818d71a0a0fafad_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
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
# arguments: #frontier_stored#9818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#9819 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#9820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#9821 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#9824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_size#9825 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#9827 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#9828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #push_pull_condition#9830, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_630a0b29c60840009640a9cca8df8c92_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v23[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v24[] := (v22[] <= v23[])
        return v7,v9,v10,v11,v12,v4,v13,v14,v15,v16,v24,v17,v18,v19,v20,v21
    end
end)

function kernel_630a0b29c60840009640a9cca8df8c92(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_630a0b29c60840009640a9cca8df8c92_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23, glam_s_v24)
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
# arguments: ##frontier_alt#9831_size#9855 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#9856 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9831_size#9857 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#9858 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#9860 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9853 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9854 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_est#9861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_use_dense#9852 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9852, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_84483a9288394602b0e1555b0bd37204_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v23,v12,v13,v4,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_84483a9288394602b0e1555b0bd37204(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_84483a9288394602b0e1555b0bd37204_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
# arguments: #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9810_alt#9847_nnz_count#9851 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited, ###frontier#9810_alt#9847_nnz_count#9851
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
    Finch.@finch_kernel function kernel_d94bd718027d4d1dafb1e58af2118434_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_d94bd718027d4d1dafb1e58af2118434(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_d94bd718027d4d1dafb1e58af2118434_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v19)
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
# arguments: ###frontier#9810_alt#9847_stored#9862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_stored#9863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_size#9864 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9865 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_use_dense#9852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9810_to_sparse#9866 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_to_sparse#9866, ##frontier#9810_use_dense#9852, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_c25f04e123c048dda60925c6562ad08f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v20,v19,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

function kernel_c25f04e123c048dda60925c6562ad08f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_c25f04e123c048dda60925c6562ad08f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, v16, glam_s_v17, v18, glam_s_v19, glam_s_v20)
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
# arguments: ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_use_dense#9852 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9852, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_85ff9445f9d94f7ca4f72c88810b31b6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_85ff9445f9d94f7ca4f72c88810b31b6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_85ff9445f9d94f7ca4f72c88810b31b6_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, v16, v17)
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
# arguments: #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_use_dense#9852 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9852, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_065e3a80c9c3410294d6a4c703f0d057_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_065e3a80c9c3410294d6a4c703f0d057(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_065e3a80c9c3410294d6a4c703f0d057_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v19)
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
# arguments: ##frontier#9810_use_dense#9852 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_532e91c49e6645ffbf24042f4a86b38f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_532e91c49e6645ffbf24042f4a86b38f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_532e91c49e6645ffbf24042f4a86b38f_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, v13, glam_s_v14, v15, glam_s_v16)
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
# arguments: ##frontier_alt#9831_size#9870 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#9871 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_size#9872 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#9873 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9831_size#9874 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_size#9868 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9869 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_est#9876 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_use_dense#9867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9867, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_bf337295f7414af1a662f8b1cf6591af_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v23,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_bf337295f7414af1a662f8b1cf6591af(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_bf337295f7414af1a662f8b1cf6591af_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
# arguments: #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9810_alt#9847_nnz_count#9851 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#10601 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited, ###frontier#9810_alt#9847_nnz_count#9851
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
    Finch.@finch_kernel function kernel_752aa05b9ced4aac895ea22cb1c4139d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_752aa05b9ced4aac895ea22cb1c4139d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_752aa05b9ced4aac895ea22cb1c4139d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19)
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
# arguments: ###frontier#9810_alt#9847_stored#9877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_stored#9878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_size#9879 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9880 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_use_dense#9867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9810_to_sparse#9881 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_to_sparse#9881, ##frontier#9810_use_dense#9867, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_c25f04e123c048dda60925c6562ad08f

# block kernel 14
# arguments: ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_use_dense#9867 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9867, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_85ff9445f9d94f7ca4f72c88810b31b6

# block kernel 15
# arguments: #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_use_dense#9867 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#10655 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9867, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_387afdc7008b4dab9eb65d7ad4bcf5d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_387afdc7008b4dab9eb65d7ad4bcf5d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_387afdc7008b4dab9eb65d7ad4bcf5d6_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19)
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
# arguments: ##frontier#9810_use_dense#9867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_532e91c49e6645ffbf24042f4a86b38f

# block kernel 17
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#9823 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#10088 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited, #unvisited_nnz_count#9823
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
    Finch.@finch_kernel function kernel_6ea26f63da0c48ec8e01cf2412e948ad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_6ea26f63da0c48ec8e01cf2412e948ad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_6ea26f63da0c48ec8e01cf2412e948ad_scalars(v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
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
# arguments: #frontier_stored#9818 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#9819 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#9820 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#9821 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#9824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_size#9825 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#9827 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #push_pull_cost#9828 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#9829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#9830 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #push_pull_condition#9830, G, frontier, level, level_idx, unvisited
# reuses kernel_630a0b29c60840009640a9cca8df8c92

# block kernel 19
# arguments: #frontier_stored#9885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#9886 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#9887 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#9888 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#9890 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9883 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9884 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_est#9891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_use_dense#9882 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9882, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_28073c176c0748679e26d280e8242966_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v23[] := (v22[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v23,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v21
    end
end)

function kernel_28073c176c0748679e26d280e8242966(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23)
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
    glam_results = kernel_28073c176c0748679e26d280e8242966_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18, v19, glam_s_v20, v21, glam_s_v22, glam_s_v23)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9810_alt#9847_nnz_count#9851 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited, ###frontier#9810_alt#9847_nnz_count#9851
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
    Finch.@finch_kernel function kernel_c2c7a05906ca438097ece514d1e5b1cd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_c2c7a05906ca438097ece514d1e5b1cd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_c2c7a05906ca438097ece514d1e5b1cd_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v19)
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
# arguments: ###frontier#9810_alt#9847_stored#9892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_stored#9893 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_size#9894 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9895 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_use_dense#9882 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9810_to_sparse#9896 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_to_sparse#9896, ##frontier#9810_use_dense#9882, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_c25f04e123c048dda60925c6562ad08f

# block kernel 22
# arguments: ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_use_dense#9882 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9882, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_85ff9445f9d94f7ca4f72c88810b31b6

# block kernel 23
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_use_dense#9882 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9882, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_2a93a7da162a47fe970463bcf51a2be1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_2a93a7da162a47fe970463bcf51a2be1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_2a93a7da162a47fe970463bcf51a2be1_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v19)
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
# arguments: ##frontier#9810_use_dense#9882 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_532e91c49e6645ffbf24042f4a86b38f

# block kernel 25
# arguments: #frontier_stored#9900 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#9901 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_size#9902 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#9903 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#9904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#9906 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9898 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9899 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_est#9907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_use_dense#9897 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9897, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_8f16804fb49b4425a3f33def9698b0e8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v24[] := (v23[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v5,v11,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

function kernel_8f16804fb49b4425a3f33def9698b0e8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24)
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
    glam_results = kernel_8f16804fb49b4425a3f33def9698b0e8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18, v19, v20, glam_s_v21, v22, glam_s_v23, glam_s_v24)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#9810_alt#9847_nnz_count#9851 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#11325 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited, ###frontier#9810_alt#9847_nnz_count#9851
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
    Finch.@finch_kernel function kernel_84094f67c649494c9b29e45f62eb9761_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_84094f67c649494c9b29e45f62eb9761(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_84094f67c649494c9b29e45f62eb9761_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, glam_s_v15, v16, v17, v18, v19)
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
# arguments: ###frontier#9810_alt#9847_stored#9908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_stored#9909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#9810_alt#9847_size#9910 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#9810_alt#9847_size#9911 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_use_dense#9897 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#9810_to_sparse#9912 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_to_sparse#9912, ##frontier#9810_use_dense#9897, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_c25f04e123c048dda60925c6562ad08f

# block kernel 28
# arguments: ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_use_dense#9897 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9897, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_85ff9445f9d94f7ca4f72c88810b31b6

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_use_dense#9897 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #short_circuit#11379 :: ShortCircuitScalarFType(_fill_value=StaticFill(False), _element_type=finch.bool)
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_use_dense#9897, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_c973c2175d2d48629906a36fadc137b8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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

function kernel_c973c2175d2d48629906a36fadc137b8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_c973c2175d2d48629906a36fadc137b8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, v15, v16, v17, v18, v19)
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
# arguments: ##frontier#9810_use_dense#9897 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited
# reuses kernel_532e91c49e6645ffbf24042f4a86b38f

# block kernel 31
# arguments: ##frontier#9810_stored#9839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_stored#9840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9831_size#9837 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9831_size#9838 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#9841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_18b519615988441a8d1e49db6ba31c24_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v15,v16,v17,v18,v19
    end
end)

function kernel_18b519615988441a8d1e49db6ba31c24(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_18b519615988441a8d1e49db6ba31c24_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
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
# arguments: ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#9831_nnz_count#9835 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited, ##frontier_alt#9831_nnz_count#9835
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
    Finch.@finch_kernel function kernel_9204753e40d54d7587e42e7805083990_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_9204753e40d54d7587e42e7805083990(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_9204753e40d54d7587e42e7805083990_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##frontier_alt#9831_stored#9842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9831_stored#9843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9831_size#9844 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9831_size#9845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#9846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_to_sparse#9846, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_ce22a06cd1a2498eb810da5b1693c422_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v21,v20,v15,v16,v17,v18,v19
    end
end)

function kernel_ce22a06cd1a2498eb810da5b1693c422(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21)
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
    glam_results = kernel_ce22a06cd1a2498eb810da5b1693c422_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17, glam_s_v18, v19, glam_s_v20, glam_s_v21)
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
# arguments: ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_5a4c70c3835245fa86513d4e0af29a76_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_5a4c70c3835245fa86513d4e0af29a76(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_5a4c70c3835245fa86513d4e0af29a76_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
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
# arguments: ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
# reuses kernel_5a4c70c3835245fa86513d4e0af29a76

# block kernel 36
# arguments: ##frontier#9810_stored#9839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_stored#9840 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9831_size#9837 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9831_size#9838 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#9841 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
# reuses kernel_18b519615988441a8d1e49db6ba31c24

# block kernel 37
# arguments: #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#9831_nnz_count#9835 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, G, frontier, level, level_idx, unvisited, ##frontier_alt#9831_nnz_count#9835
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
    Finch.@finch_kernel function kernel_414529fbbd084976b5459fc71a6f91f0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_414529fbbd084976b5459fc71a6f91f0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_414529fbbd084976b5459fc71a6f91f0_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, v14, v15, glam_s_v16, v17, v18)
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
# arguments: ##frontier_alt#9831_stored#9842 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9831_stored#9843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#9831_size#9844 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#9831_size#9845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#9846 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_to_sparse#9846, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
# reuses kernel_ce22a06cd1a2498eb810da5b1693c422

# block kernel 39
# arguments: #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_23abf1a267e2451d9087864d4fd4baf2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_23abf1a267e2451d9087864d4fd4baf2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_23abf1a267e2451d9087864d4fd4baf2_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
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
# arguments: #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_e6608711bcec42dbb9716c589429f2b4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_e6608711bcec42dbb9716c589429f2b4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_e6608711bcec42dbb9716c589429f2b4_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v17, v18)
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
# arguments: #frontier_use_dense#9836 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9834 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_in_dense#9834, #frontier_use_dense#9836, G, frontier, level, level_idx, unvisited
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
    Finch.@finch_kernel function kernel_43f51e15f74443c4a6ed9736cd43cce3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v0,v13,v14,v15,v1,v16
    end
end)

function kernel_43f51e15f74443c4a6ed9736cd43cce3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_43f51e15f74443c4a6ed9736cd43cce3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, v15, v16, glam_s_v17)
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
# arguments: ##frontier_alt#9831_stored#9918 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9834 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_in_dense#9834, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_353d193be65d45b3963b6b06beac4ce9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18,v17
    end
end)

function kernel_353d193be65d45b3963b6b06beac4ce9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_353d193be65d45b3963b6b06beac4ce9_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, v15, glam_s_v16, v17, glam_s_v18)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#9817_stored#9826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#9817_stored#9905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#9810_alt#9847 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#9810_in_dense#9850 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#9817 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#9822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#9889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#9810 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#9831 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#9834 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#9817_stored#9826, ##G_T#9817_stored#9875, ##G_T#9817_stored#9905, ##frontier#9810_alt#9847, ##frontier#9810_in_dense#9850, #G_T#9817, #G_stored#9822, #G_stored#9859, #G_stored#9889, #frontier#9810, #frontier_alt#9831, #frontier_in_dense#9834, G, frontier, level, level_idx, nonempty, unvisited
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
    Finch.@finch_kernel function kernel_ecf15d42b6254d33a3fe07aadff8b806_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                v17[] |= v0[v35,v34]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v17,v16
    end
end)

function kernel_ecf15d42b6254d33a3fe07aadff8b806(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_ecf15d42b6254d33a3fe07aadff8b806_scalars(v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, v13, v14, glam_s_v15, v16, glam_s_v17, v18, v19)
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
    local nS0, nG0, level, unvisited, _unvisited_nnz_count_9823, frontier, level_idx, nonempty, _init_arg_9811, _init_arg_9812, _frontier_9810, _G_T_9817, _G_stored_9822, __G_T_9817_stored_9826, _init_arg_9832, _init_arg_9833, _frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, _frontier_in_dense_9834, _init_arg_9848, _init_arg_9849, __frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, __frontier_9810_in_dense_9850, _G_stored_9859, __G_T_9817_stored_9875, _G_stored_9889, __G_T_9817_stored_9905, _unvisited_nnz_delta_10031, _frontier_stored_9818, _unvisited_size_9819, _frontier_stored_9820, _G_size_9821, _unvisited_stored_9824, __G_T_9817_size_9825, _frontier_size_9827, _push_pull_cost_9828, _push_pull_cost_9829, _push_pull_condition_9830, ___frontier_9810_alt_9847_size_9853, ___frontier_9810_alt_9847_size_9854, __frontier_alt_9831_size_9855, _unvisited_size_9856, __frontier_alt_9831_size_9857, _G_size_9858, _unvisited_size_9860, __frontier_9810_est_9861, __frontier_9810_use_dense_9852, ___frontier_9810_alt_9847_stored_9862, ___frontier_9810_alt_9847_stored_9863, ___frontier_9810_alt_9847_size_9864, ___frontier_9810_alt_9847_size_9865, __frontier_9810_to_sparse_9866, ___frontier_9810_alt_9847_size_9868, ___frontier_9810_alt_9847_size_9869, __frontier_alt_9831_size_9870, _unvisited_size_9871, __G_T_9817_size_9872, _unvisited_size_9873, __frontier_alt_9831_size_9874, __frontier_9810_est_9876, __frontier_9810_use_dense_9867, _short_circuit_10601, ___frontier_9810_alt_9847_stored_9877, ___frontier_9810_alt_9847_stored_9878, ___frontier_9810_alt_9847_size_9879, ___frontier_9810_alt_9847_size_9880, __frontier_9810_to_sparse_9881, _short_circuit_10655, _unvisited_nnz_delta_10088, ___frontier_9810_alt_9847_size_9883, ___frontier_9810_alt_9847_size_9884, _frontier_stored_9885, _unvisited_size_9886, _frontier_stored_9887, _G_size_9888, _unvisited_size_9890, __frontier_9810_est_9891, __frontier_9810_use_dense_9882, ___frontier_9810_alt_9847_stored_9892, ___frontier_9810_alt_9847_stored_9893, ___frontier_9810_alt_9847_size_9894, ___frontier_9810_alt_9847_size_9895, __frontier_9810_to_sparse_9896, ___frontier_9810_alt_9847_size_9898, ___frontier_9810_alt_9847_size_9899, _frontier_stored_9900, _unvisited_size_9901, __G_T_9817_size_9902, _unvisited_size_9903, _frontier_stored_9904, _frontier_size_9906, __frontier_9810_est_9907, __frontier_9810_use_dense_9897, _short_circuit_11325, ___frontier_9810_alt_9847_stored_9908, ___frontier_9810_alt_9847_stored_9909, ___frontier_9810_alt_9847_size_9910, ___frontier_9810_alt_9847_size_9911, __frontier_9810_to_sparse_9912, _short_circuit_11379, __frontier_alt_9831_size_9837, __frontier_alt_9831_size_9838, __frontier_9810_stored_9839, __frontier_9810_stored_9840, _frontier_est_9841, _frontier_use_dense_9836, __frontier_alt_9831_stored_9842, __frontier_alt_9831_stored_9843, __frontier_alt_9831_size_9844, __frontier_alt_9831_size_9845, _frontier_to_sparse_9846, __frontier_alt_9831_stored_9918
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    level = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, fill(Int64(0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    _unvisited_nnz_count_9823 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_9823 = glam_release!(_unvisited_nnz_count_9823, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    level_idx = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_9823 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (G, frontier, level, level_idx, nonempty, unvisited, _unvisited_nnz_count_9823, ) = kernel_5923c0dc1366467590108b27f1cad0dd(S, unvisited, G, level, frontier, level_idx, nonempty, _unvisited_nnz_count_9823, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_9811 = glam_size(frontier, 0)
    _init_arg_9812 = glam_size(frontier, 1)
    _frontier_9810 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9811[]) * Int(_init_arg_9812[]))), Int(_init_arg_9812[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_9811[]) + 1)), zeros(Bool, Int(_init_arg_9811[]) * Int(_init_arg_9812[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_9811[])))
    _init_arg_9811 = glam_release!(_init_arg_9811, glam_args)
    _init_arg_9812 = glam_release!(_init_arg_9812, glam_args)
    _G_T_9817 = glam_transpose(G, (1, 0,))
    _G_stored_9822 = glam_dimension_size(G, 1)
    __G_T_9817_stored_9826 = glam_dimension_size(_G_T_9817, 1)
    _init_arg_9832 = glam_size(frontier, 0)
    _init_arg_9833 = glam_size(frontier, 1)
    _frontier_alt_9831 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9832[]) * Int(_init_arg_9833[]))), Int(_init_arg_9833[])), Int(_init_arg_9832[])))
    _init_arg_9832 = glam_release!(_init_arg_9832, glam_args)
    _init_arg_9833 = glam_release!(_init_arg_9833, glam_args)
    __frontier_alt_9831_nnz_count_9835 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_9834 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_9817_stored_9826, _G_T_9817, _G_stored_9822, _frontier_9810, _frontier_alt_9831, _frontier_in_dense_9834, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_7a513e001a4e46fa9952ab234808cc78(__G_T_9817_stored_9826, _G_T_9817, _G_stored_9822, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_9834)
    _init_arg_9848 = glam_size(_frontier_9810, 0)
    _init_arg_9849 = glam_size(_frontier_9810, 1)
    __frontier_9810_alt_9847 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_9848[]) * Int(_init_arg_9849[]))), Int(_init_arg_9849[])), Int(_init_arg_9848[])))
    _init_arg_9848 = glam_release!(_init_arg_9848, glam_args)
    _init_arg_9849 = glam_release!(_init_arg_9849, glam_args)
    ___frontier_9810_alt_9847_nnz_count_9851 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_9810_in_dense_9850 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_9817_stored_9826, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _frontier_9810, _frontier_alt_9831, _frontier_in_dense_9834, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_ae92887b8df446c98189b4e875ef0e2a(__G_T_9817_stored_9826, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _frontier_9810, _frontier_alt_9831, _frontier_in_dense_9834, G, frontier, level, level_idx, nonempty, unvisited, __frontier_9810_in_dense_9850)
    _G_stored_9859 = glam_dimension_size(G, 1)
    __G_T_9817_stored_9875 = glam_dimension_size(_G_T_9817, 1)
    _G_stored_9889 = glam_dimension_size(G, 1)
    __G_T_9817_stored_9905 = glam_dimension_size(_G_T_9817, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_9810_in_dense_9850 = glam_release!(__frontier_9810_in_dense_9850, glam_args)
        if _frontier_in_dense_9834[]
            _frontier_in_dense_9834 = glam_release!(_frontier_in_dense_9834, glam_args)
            _unvisited_nnz_delta_10031 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_9823, ) = kernel_78ed469c74344b6c9818d71a0a0fafad(level, _frontier_alt_9831, level_idx, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, G, frontier, _unvisited_nnz_count_9823, _unvisited_nnz_delta_10031, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_10031 = glam_release!(_unvisited_nnz_delta_10031, glam_args)
            _frontier_stored_9818 = glam_nnz(_frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, 0)
            _unvisited_size_9819 = glam_size(unvisited, 0)
            _frontier_stored_9820 = glam_nnz(_frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, 1)
            _G_size_9821 = glam_size(G, 0)
            _unvisited_stored_9824 = glam_nnz(unvisited, _unvisited_nnz_count_9823, 1)
            __G_T_9817_size_9825 = glam_size(_G_T_9817, 0)
            _frontier_size_9827 = glam_size(_frontier_alt_9831, 1)
            _push_pull_cost_9828 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_9829 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_9830 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _push_pull_condition_9830, G, frontier, level, level_idx, unvisited, ) = kernel_630a0b29c60840009640a9cca8df8c92(_frontier_stored_9818, _unvisited_size_9819, _frontier_stored_9820, _G_size_9821, _G_stored_9822, _unvisited_stored_9824, __G_T_9817_size_9825, __G_T_9817_stored_9826, _frontier_size_9827, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _push_pull_cost_9828, _push_pull_cost_9829, _push_pull_condition_9830)
            __G_T_9817_size_9825 = glam_release!(__G_T_9817_size_9825, glam_args)
            _G_size_9821 = glam_release!(_G_size_9821, glam_args)
            _frontier_size_9827 = glam_release!(_frontier_size_9827, glam_args)
            _frontier_stored_9818 = glam_release!(_frontier_stored_9818, glam_args)
            _frontier_stored_9820 = glam_release!(_frontier_stored_9820, glam_args)
            _push_pull_cost_9828 = glam_release!(_push_pull_cost_9828, glam_args)
            _push_pull_cost_9829 = glam_release!(_push_pull_cost_9829, glam_args)
            _unvisited_size_9819 = glam_release!(_unvisited_size_9819, glam_args)
            _unvisited_stored_9824 = glam_release!(_unvisited_stored_9824, glam_args)
            if _push_pull_condition_9830[]
                _push_pull_condition_9830 = glam_release!(_push_pull_condition_9830, glam_args)
                ___frontier_9810_alt_9847_size_9853 = glam_size(__frontier_9810_alt_9847, 0)
                ___frontier_9810_alt_9847_size_9854 = glam_size(__frontier_9810_alt_9847, 1)
                __frontier_alt_9831_size_9855 = glam_size(_frontier_alt_9831, 0)
                _unvisited_size_9856 = glam_size(unvisited, 0)
                __frontier_alt_9831_size_9857 = glam_size(_frontier_alt_9831, 1)
                _G_size_9858 = glam_size(G, 0)
                _unvisited_size_9860 = glam_size(unvisited, 1)
                __frontier_9810_est_9861 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9810_use_dense_9852 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9852, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_84483a9288394602b0e1555b0bd37204(__frontier_alt_9831_size_9855, _unvisited_size_9856, __frontier_alt_9831_size_9857, _G_size_9858, _G_stored_9859, _unvisited_size_9860, ___frontier_9810_alt_9847_size_9853, ___frontier_9810_alt_9847_size_9854, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_est_9861, __frontier_9810_use_dense_9852)
                ___frontier_9810_alt_9847_size_9853 = glam_release!(___frontier_9810_alt_9847_size_9853, glam_args)
                ___frontier_9810_alt_9847_size_9854 = glam_release!(___frontier_9810_alt_9847_size_9854, glam_args)
                __frontier_9810_est_9861 = glam_release!(__frontier_9810_est_9861, glam_args)
                __frontier_alt_9831_size_9855 = glam_release!(__frontier_alt_9831_size_9855, glam_args)
                __frontier_alt_9831_size_9857 = glam_release!(__frontier_alt_9831_size_9857, glam_args)
                _G_size_9858 = glam_release!(_G_size_9858, glam_args)
                _unvisited_size_9856 = glam_release!(_unvisited_size_9856, glam_args)
                _unvisited_size_9860 = glam_release!(_unvisited_size_9860, glam_args)
                if __frontier_9810_use_dense_9852[]
                    ___frontier_9810_alt_9847_nnz_count_9851 = glam_release!(___frontier_9810_alt_9847_nnz_count_9851, glam_args)
                    __frontier_9810_alt_9847 = glam_release!(__frontier_9810_alt_9847, glam_args)
                    __frontier_9810_alt_9847 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_9831, 0), finch_size(G, 1), ))
                    ___frontier_9810_alt_9847_nnz_count_9851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ___frontier_9810_alt_9847_nnz_count_9851, ) = kernel_d94bd718027d4d1dafb1e58af2118434(_frontier_alt_9831, G, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, frontier, level, level_idx, __frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, finch_size(_frontier_alt_9831, 0), finch_size(_frontier_alt_9831, 1), finch_size(G, 1))
                    __frontier_9810_use_dense_9852 = glam_release!(__frontier_9810_use_dense_9852, glam_args)
                    ___frontier_9810_alt_9847_stored_9862 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 0)
                    ___frontier_9810_alt_9847_stored_9863 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 1)
                    ___frontier_9810_alt_9847_size_9864 = glam_size(__frontier_9810_alt_9847, 0)
                    ___frontier_9810_alt_9847_size_9865 = glam_size(__frontier_9810_alt_9847, 1)
                    __frontier_9810_use_dense_9852 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9810_to_sparse_9866 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_to_sparse_9866, __frontier_9810_use_dense_9852, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_c25f04e123c048dda60925c6562ad08f(___frontier_9810_alt_9847_stored_9862, ___frontier_9810_alt_9847_stored_9863, ___frontier_9810_alt_9847_size_9864, ___frontier_9810_alt_9847_size_9865, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_use_dense_9852, __frontier_9810_to_sparse_9866)
                    ___frontier_9810_alt_9847_size_9864 = glam_release!(___frontier_9810_alt_9847_size_9864, glam_args)
                    ___frontier_9810_alt_9847_size_9865 = glam_release!(___frontier_9810_alt_9847_size_9865, glam_args)
                    ___frontier_9810_alt_9847_stored_9862 = glam_release!(___frontier_9810_alt_9847_stored_9862, glam_args)
                    ___frontier_9810_alt_9847_stored_9863 = glam_release!(___frontier_9810_alt_9847_stored_9863, glam_args)
                    if __frontier_9810_to_sparse_9866[]
                        __frontier_9810_to_sparse_9866 = glam_release!(__frontier_9810_to_sparse_9866, glam_args)
                        _frontier_9810 = glam_release!(_frontier_9810, glam_args)
                        _frontier_9810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1), ))
                        (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9852, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_85ff9445f9d94f7ca4f72c88810b31b6(__frontier_9810_alt_9847, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_use_dense_9852, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _frontier_9810, finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1))
                    else
                        __frontier_9810_to_sparse_9866 = glam_release!(__frontier_9810_to_sparse_9866, glam_args)
                    end
                else
                    _frontier_9810 = glam_release!(_frontier_9810, glam_args)
                    _frontier_9810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_9831, 0), finch_size(G, 1), ))
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9852, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_065e3a80c9c3410294d6a4c703f0d057(_frontier_alt_9831, G, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9852, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, frontier, level, level_idx, _frontier_9810, finch_size(_frontier_alt_9831, 0), finch_size(_frontier_alt_9831, 1), finch_size(G, 1))
                end
                __frontier_9810_in_dense_9850 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_532e91c49e6645ffbf24042f4a86b38f(__frontier_9810_use_dense_9852, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_in_dense_9850)
                __frontier_9810_use_dense_9852 = glam_release!(__frontier_9810_use_dense_9852, glam_args)
            else
                _push_pull_condition_9830 = glam_release!(_push_pull_condition_9830, glam_args)
                ___frontier_9810_alt_9847_size_9868 = glam_size(__frontier_9810_alt_9847, 0)
                ___frontier_9810_alt_9847_size_9869 = glam_size(__frontier_9810_alt_9847, 1)
                __frontier_alt_9831_size_9870 = glam_size(_frontier_alt_9831, 0)
                _unvisited_size_9871 = glam_size(unvisited, 0)
                __G_T_9817_size_9872 = glam_size(_G_T_9817, 0)
                _unvisited_size_9873 = glam_size(unvisited, 1)
                __frontier_alt_9831_size_9874 = glam_size(_frontier_alt_9831, 1)
                __frontier_9810_est_9876 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9810_use_dense_9867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9867, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_bf337295f7414af1a662f8b1cf6591af(__frontier_alt_9831_size_9870, _unvisited_size_9871, __G_T_9817_size_9872, _unvisited_size_9873, __frontier_alt_9831_size_9874, __G_T_9817_stored_9875, ___frontier_9810_alt_9847_size_9868, ___frontier_9810_alt_9847_size_9869, __G_T_9817_stored_9826, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_est_9876, __frontier_9810_use_dense_9867)
                ___frontier_9810_alt_9847_size_9868 = glam_release!(___frontier_9810_alt_9847_size_9868, glam_args)
                ___frontier_9810_alt_9847_size_9869 = glam_release!(___frontier_9810_alt_9847_size_9869, glam_args)
                __G_T_9817_size_9872 = glam_release!(__G_T_9817_size_9872, glam_args)
                __frontier_9810_est_9876 = glam_release!(__frontier_9810_est_9876, glam_args)
                __frontier_alt_9831_size_9870 = glam_release!(__frontier_alt_9831_size_9870, glam_args)
                __frontier_alt_9831_size_9874 = glam_release!(__frontier_alt_9831_size_9874, glam_args)
                _unvisited_size_9871 = glam_release!(_unvisited_size_9871, glam_args)
                _unvisited_size_9873 = glam_release!(_unvisited_size_9873, glam_args)
                if __frontier_9810_use_dense_9867[]
                    ___frontier_9810_alt_9847_nnz_count_9851 = glam_release!(___frontier_9810_alt_9847_nnz_count_9851, glam_args)
                    __frontier_9810_alt_9847 = glam_release!(__frontier_9810_alt_9847, glam_args)
                    __frontier_9810_alt_9847 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_9831, 0), finch_size(_G_T_9817, 0), ))
                    ___frontier_9810_alt_9847_nnz_count_9851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_10601 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ___frontier_9810_alt_9847_nnz_count_9851, ) = kernel_752aa05b9ced4aac895ea22cb1c4139d(_frontier_alt_9831, _G_T_9817, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, G, frontier, level, level_idx, __frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, _short_circuit_10601, finch_size(_frontier_alt_9831, 0), finch_size(_frontier_alt_9831, 1), finch_size(_G_T_9817, 0))
                    __frontier_9810_use_dense_9867 = glam_release!(__frontier_9810_use_dense_9867, glam_args)
                    _short_circuit_10601 = glam_release!(_short_circuit_10601, glam_args)
                    ___frontier_9810_alt_9847_stored_9877 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 0)
                    ___frontier_9810_alt_9847_stored_9878 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 1)
                    ___frontier_9810_alt_9847_size_9879 = glam_size(__frontier_9810_alt_9847, 0)
                    ___frontier_9810_alt_9847_size_9880 = glam_size(__frontier_9810_alt_9847, 1)
                    __frontier_9810_use_dense_9867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9810_to_sparse_9881 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_to_sparse_9881, __frontier_9810_use_dense_9867, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_c25f04e123c048dda60925c6562ad08f(___frontier_9810_alt_9847_stored_9877, ___frontier_9810_alt_9847_stored_9878, ___frontier_9810_alt_9847_size_9879, ___frontier_9810_alt_9847_size_9880, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_use_dense_9867, __frontier_9810_to_sparse_9881)
                    ___frontier_9810_alt_9847_size_9879 = glam_release!(___frontier_9810_alt_9847_size_9879, glam_args)
                    ___frontier_9810_alt_9847_size_9880 = glam_release!(___frontier_9810_alt_9847_size_9880, glam_args)
                    ___frontier_9810_alt_9847_stored_9877 = glam_release!(___frontier_9810_alt_9847_stored_9877, glam_args)
                    ___frontier_9810_alt_9847_stored_9878 = glam_release!(___frontier_9810_alt_9847_stored_9878, glam_args)
                    if __frontier_9810_to_sparse_9881[]
                        __frontier_9810_to_sparse_9881 = glam_release!(__frontier_9810_to_sparse_9881, glam_args)
                        _frontier_9810 = glam_release!(_frontier_9810, glam_args)
                        _frontier_9810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1), ))
                        (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9867, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_85ff9445f9d94f7ca4f72c88810b31b6(__frontier_9810_alt_9847, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_use_dense_9867, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _frontier_9810, finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1))
                    else
                        __frontier_9810_to_sparse_9881 = glam_release!(__frontier_9810_to_sparse_9881, glam_args)
                    end
                else
                    _frontier_9810 = glam_release!(_frontier_9810, glam_args)
                    _frontier_9810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_9831, 0), finch_size(_G_T_9817, 0), ))
                    _short_circuit_10655 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9867, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_387afdc7008b4dab9eb65d7ad4bcf5d6(_frontier_alt_9831, _G_T_9817, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9867, _G_stored_9822, _G_stored_9859, _G_stored_9889, G, frontier, level, level_idx, _frontier_9810, _short_circuit_10655, finch_size(_frontier_alt_9831, 0), finch_size(_frontier_alt_9831, 1), finch_size(_G_T_9817, 0))
                    _short_circuit_10655 = glam_release!(_short_circuit_10655, glam_args)
                end
                __frontier_9810_in_dense_9850 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_532e91c49e6645ffbf24042f4a86b38f(__frontier_9810_use_dense_9867, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_in_dense_9850)
                __frontier_9810_use_dense_9867 = glam_release!(__frontier_9810_use_dense_9867, glam_args)
            end
        else
            _frontier_in_dense_9834 = glam_release!(_frontier_in_dense_9834, glam_args)
            _unvisited_nnz_delta_10088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _unvisited_nnz_count_9823, ) = kernel_6ea26f63da0c48ec8e01cf2412e948ad(level, frontier, level_idx, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, _unvisited_nnz_count_9823, _unvisited_nnz_delta_10088, finch_size(level, 0), finch_size(level, 1))
            _unvisited_nnz_delta_10088 = glam_release!(_unvisited_nnz_delta_10088, glam_args)
            _frontier_stored_9818 = glam_dimension_size(frontier, 0)
            _unvisited_size_9819 = glam_size(unvisited, 0)
            _frontier_stored_9820 = glam_dimension_size(frontier, 1)
            _G_size_9821 = glam_size(G, 0)
            _unvisited_stored_9824 = glam_nnz(unvisited, _unvisited_nnz_count_9823, 1)
            __G_T_9817_size_9825 = glam_size(_G_T_9817, 0)
            _frontier_size_9827 = glam_size(frontier, 1)
            _push_pull_cost_9828 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_cost_9829 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _push_pull_condition_9830 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _push_pull_condition_9830, G, frontier, level, level_idx, unvisited, ) = kernel_630a0b29c60840009640a9cca8df8c92(_frontier_stored_9818, _unvisited_size_9819, _frontier_stored_9820, _G_size_9821, _G_stored_9822, _unvisited_stored_9824, __G_T_9817_size_9825, __G_T_9817_stored_9826, _frontier_size_9827, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _push_pull_cost_9828, _push_pull_cost_9829, _push_pull_condition_9830)
            __G_T_9817_size_9825 = glam_release!(__G_T_9817_size_9825, glam_args)
            _G_size_9821 = glam_release!(_G_size_9821, glam_args)
            _frontier_size_9827 = glam_release!(_frontier_size_9827, glam_args)
            _frontier_stored_9818 = glam_release!(_frontier_stored_9818, glam_args)
            _frontier_stored_9820 = glam_release!(_frontier_stored_9820, glam_args)
            _push_pull_cost_9828 = glam_release!(_push_pull_cost_9828, glam_args)
            _push_pull_cost_9829 = glam_release!(_push_pull_cost_9829, glam_args)
            _unvisited_size_9819 = glam_release!(_unvisited_size_9819, glam_args)
            _unvisited_stored_9824 = glam_release!(_unvisited_stored_9824, glam_args)
            if _push_pull_condition_9830[]
                _push_pull_condition_9830 = glam_release!(_push_pull_condition_9830, glam_args)
                ___frontier_9810_alt_9847_size_9883 = glam_size(__frontier_9810_alt_9847, 0)
                ___frontier_9810_alt_9847_size_9884 = glam_size(__frontier_9810_alt_9847, 1)
                _frontier_stored_9885 = glam_dimension_size(frontier, 0)
                _unvisited_size_9886 = glam_size(unvisited, 0)
                _frontier_stored_9887 = glam_dimension_size(frontier, 1)
                _G_size_9888 = glam_size(G, 0)
                _unvisited_size_9890 = glam_size(unvisited, 1)
                __frontier_9810_est_9891 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9810_use_dense_9882 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9882, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_28073c176c0748679e26d280e8242966(_frontier_stored_9885, _unvisited_size_9886, _frontier_stored_9887, _G_size_9888, _G_stored_9889, _unvisited_size_9890, ___frontier_9810_alt_9847_size_9883, ___frontier_9810_alt_9847_size_9884, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_est_9891, __frontier_9810_use_dense_9882)
                ___frontier_9810_alt_9847_size_9883 = glam_release!(___frontier_9810_alt_9847_size_9883, glam_args)
                ___frontier_9810_alt_9847_size_9884 = glam_release!(___frontier_9810_alt_9847_size_9884, glam_args)
                __frontier_9810_est_9891 = glam_release!(__frontier_9810_est_9891, glam_args)
                _G_size_9888 = glam_release!(_G_size_9888, glam_args)
                _frontier_stored_9885 = glam_release!(_frontier_stored_9885, glam_args)
                _frontier_stored_9887 = glam_release!(_frontier_stored_9887, glam_args)
                _unvisited_size_9886 = glam_release!(_unvisited_size_9886, glam_args)
                _unvisited_size_9890 = glam_release!(_unvisited_size_9890, glam_args)
                if __frontier_9810_use_dense_9882[]
                    ___frontier_9810_alt_9847_nnz_count_9851 = glam_release!(___frontier_9810_alt_9847_nnz_count_9851, glam_args)
                    __frontier_9810_alt_9847 = glam_release!(__frontier_9810_alt_9847, glam_args)
                    __frontier_9810_alt_9847 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_9810_alt_9847_nnz_count_9851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ___frontier_9810_alt_9847_nnz_count_9851, ) = kernel_c2c7a05906ca438097ece514d1e5b1cd(frontier, G, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, level, level_idx, __frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    __frontier_9810_use_dense_9882 = glam_release!(__frontier_9810_use_dense_9882, glam_args)
                    ___frontier_9810_alt_9847_stored_9892 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 0)
                    ___frontier_9810_alt_9847_stored_9893 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 1)
                    ___frontier_9810_alt_9847_size_9894 = glam_size(__frontier_9810_alt_9847, 0)
                    ___frontier_9810_alt_9847_size_9895 = glam_size(__frontier_9810_alt_9847, 1)
                    __frontier_9810_use_dense_9882 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9810_to_sparse_9896 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_to_sparse_9896, __frontier_9810_use_dense_9882, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_c25f04e123c048dda60925c6562ad08f(___frontier_9810_alt_9847_stored_9892, ___frontier_9810_alt_9847_stored_9893, ___frontier_9810_alt_9847_size_9894, ___frontier_9810_alt_9847_size_9895, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_use_dense_9882, __frontier_9810_to_sparse_9896)
                    ___frontier_9810_alt_9847_size_9894 = glam_release!(___frontier_9810_alt_9847_size_9894, glam_args)
                    ___frontier_9810_alt_9847_size_9895 = glam_release!(___frontier_9810_alt_9847_size_9895, glam_args)
                    ___frontier_9810_alt_9847_stored_9892 = glam_release!(___frontier_9810_alt_9847_stored_9892, glam_args)
                    ___frontier_9810_alt_9847_stored_9893 = glam_release!(___frontier_9810_alt_9847_stored_9893, glam_args)
                    if __frontier_9810_to_sparse_9896[]
                        __frontier_9810_to_sparse_9896 = glam_release!(__frontier_9810_to_sparse_9896, glam_args)
                        _frontier_9810 = glam_release!(_frontier_9810, glam_args)
                        _frontier_9810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1), ))
                        (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9882, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_85ff9445f9d94f7ca4f72c88810b31b6(__frontier_9810_alt_9847, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_use_dense_9882, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _frontier_9810, finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1))
                    else
                        __frontier_9810_to_sparse_9896 = glam_release!(__frontier_9810_to_sparse_9896, glam_args)
                    end
                else
                    _frontier_9810 = glam_release!(_frontier_9810, glam_args)
                    _frontier_9810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9882, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_2a93a7da162a47fe970463bcf51a2be1(frontier, G, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9882, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_alt_9831, level, level_idx, _frontier_9810, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_9810_in_dense_9850 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_532e91c49e6645ffbf24042f4a86b38f(__frontier_9810_use_dense_9882, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_in_dense_9850)
                __frontier_9810_use_dense_9882 = glam_release!(__frontier_9810_use_dense_9882, glam_args)
            else
                _push_pull_condition_9830 = glam_release!(_push_pull_condition_9830, glam_args)
                ___frontier_9810_alt_9847_size_9898 = glam_size(__frontier_9810_alt_9847, 0)
                ___frontier_9810_alt_9847_size_9899 = glam_size(__frontier_9810_alt_9847, 1)
                _frontier_stored_9900 = glam_dimension_size(frontier, 0)
                _unvisited_size_9901 = glam_size(unvisited, 0)
                __G_T_9817_size_9902 = glam_size(_G_T_9817, 0)
                _unvisited_size_9903 = glam_size(unvisited, 1)
                _frontier_stored_9904 = glam_dimension_size(frontier, 1)
                _frontier_size_9906 = glam_size(frontier, 1)
                __frontier_9810_est_9907 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_9810_use_dense_9897 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9897, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_8f16804fb49b4425a3f33def9698b0e8(_frontier_stored_9900, _unvisited_size_9901, __G_T_9817_size_9902, _unvisited_size_9903, _frontier_stored_9904, __G_T_9817_stored_9905, _frontier_size_9906, ___frontier_9810_alt_9847_size_9898, ___frontier_9810_alt_9847_size_9899, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_est_9907, __frontier_9810_use_dense_9897)
                ___frontier_9810_alt_9847_size_9898 = glam_release!(___frontier_9810_alt_9847_size_9898, glam_args)
                ___frontier_9810_alt_9847_size_9899 = glam_release!(___frontier_9810_alt_9847_size_9899, glam_args)
                __G_T_9817_size_9902 = glam_release!(__G_T_9817_size_9902, glam_args)
                __frontier_9810_est_9907 = glam_release!(__frontier_9810_est_9907, glam_args)
                _frontier_size_9906 = glam_release!(_frontier_size_9906, glam_args)
                _frontier_stored_9900 = glam_release!(_frontier_stored_9900, glam_args)
                _frontier_stored_9904 = glam_release!(_frontier_stored_9904, glam_args)
                _unvisited_size_9901 = glam_release!(_unvisited_size_9901, glam_args)
                _unvisited_size_9903 = glam_release!(_unvisited_size_9903, glam_args)
                if __frontier_9810_use_dense_9897[]
                    ___frontier_9810_alt_9847_nnz_count_9851 = glam_release!(___frontier_9810_alt_9847_nnz_count_9851, glam_args)
                    __frontier_9810_alt_9847 = glam_release!(__frontier_9810_alt_9847, glam_args)
                    __frontier_9810_alt_9847 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(_G_T_9817, 0), ))
                    ___frontier_9810_alt_9847_nnz_count_9851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    _short_circuit_11325 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ___frontier_9810_alt_9847_nnz_count_9851, ) = kernel_84094f67c649494c9b29e45f62eb9761(frontier, _G_T_9817, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, level, level_idx, __frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, _short_circuit_11325, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_9817, 0))
                    __frontier_9810_use_dense_9897 = glam_release!(__frontier_9810_use_dense_9897, glam_args)
                    _short_circuit_11325 = glam_release!(_short_circuit_11325, glam_args)
                    ___frontier_9810_alt_9847_stored_9908 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 0)
                    ___frontier_9810_alt_9847_stored_9909 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 1)
                    ___frontier_9810_alt_9847_size_9910 = glam_size(__frontier_9810_alt_9847, 0)
                    ___frontier_9810_alt_9847_size_9911 = glam_size(__frontier_9810_alt_9847, 1)
                    __frontier_9810_use_dense_9897 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_9810_to_sparse_9912 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_to_sparse_9912, __frontier_9810_use_dense_9897, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_c25f04e123c048dda60925c6562ad08f(___frontier_9810_alt_9847_stored_9908, ___frontier_9810_alt_9847_stored_9909, ___frontier_9810_alt_9847_size_9910, ___frontier_9810_alt_9847_size_9911, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_use_dense_9897, __frontier_9810_to_sparse_9912)
                    ___frontier_9810_alt_9847_size_9910 = glam_release!(___frontier_9810_alt_9847_size_9910, glam_args)
                    ___frontier_9810_alt_9847_size_9911 = glam_release!(___frontier_9810_alt_9847_size_9911, glam_args)
                    ___frontier_9810_alt_9847_stored_9908 = glam_release!(___frontier_9810_alt_9847_stored_9908, glam_args)
                    ___frontier_9810_alt_9847_stored_9909 = glam_release!(___frontier_9810_alt_9847_stored_9909, glam_args)
                    if __frontier_9810_to_sparse_9912[]
                        __frontier_9810_to_sparse_9912 = glam_release!(__frontier_9810_to_sparse_9912, glam_args)
                        _frontier_9810 = glam_release!(_frontier_9810, glam_args)
                        _frontier_9810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1), ))
                        (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9897, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_85ff9445f9d94f7ca4f72c88810b31b6(__frontier_9810_alt_9847, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_use_dense_9897, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _frontier_9810, finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1))
                    else
                        __frontier_9810_to_sparse_9912 = glam_release!(__frontier_9810_to_sparse_9912, glam_args)
                    end
                else
                    _frontier_9810 = glam_release!(_frontier_9810, glam_args)
                    _frontier_9810 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_9817, 0), ))
                    _short_circuit_11379 = Finch.ShortCircuitScalar{false, Bool}()
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9897, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_c973c2175d2d48629906a36fadc137b8(frontier, _G_T_9817, unvisited, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_use_dense_9897, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_alt_9831, G, level, level_idx, _frontier_9810, _short_circuit_11379, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_9817, 0))
                    _short_circuit_11379 = glam_release!(_short_circuit_11379, glam_args)
                end
                __frontier_9810_in_dense_9850 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, ) = kernel_532e91c49e6645ffbf24042f4a86b38f(__frontier_9810_use_dense_9897, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_9810_in_dense_9850)
                __frontier_9810_use_dense_9897 = glam_release!(__frontier_9810_use_dense_9897, glam_args)
            end
        end
        __frontier_alt_9831_size_9837 = glam_size(_frontier_alt_9831, 0)
        __frontier_alt_9831_size_9838 = glam_size(_frontier_alt_9831, 1)
        if __frontier_9810_in_dense_9850[]
            __frontier_9810_stored_9839 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 0)
            __frontier_9810_stored_9840 = glam_nnz(__frontier_9810_alt_9847, ___frontier_9810_alt_9847_nnz_count_9851, 1)
            _frontier_est_9841 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_9836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_18b519615988441a8d1e49db6ba31c24(__frontier_9810_stored_9839, __frontier_9810_stored_9840, __frontier_alt_9831_size_9837, __frontier_alt_9831_size_9838, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _frontier_est_9841, _frontier_use_dense_9836)
            __frontier_9810_stored_9839 = glam_release!(__frontier_9810_stored_9839, glam_args)
            __frontier_9810_stored_9840 = glam_release!(__frontier_9810_stored_9840, glam_args)
            __frontier_alt_9831_size_9837 = glam_release!(__frontier_alt_9831_size_9837, glam_args)
            __frontier_alt_9831_size_9838 = glam_release!(__frontier_alt_9831_size_9838, glam_args)
            _frontier_est_9841 = glam_release!(_frontier_est_9841, glam_args)
            if _frontier_use_dense_9836[]
                __frontier_alt_9831_nnz_count_9835 = glam_release!(__frontier_alt_9831_nnz_count_9835, glam_args)
                _frontier_alt_9831 = glam_release!(_frontier_alt_9831, glam_args)
                _frontier_alt_9831 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1), ))
                __frontier_alt_9831_nnz_count_9835 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_alt_9831_nnz_count_9835, ) = kernel_9204753e40d54d7587e42e7805083990(__frontier_9810_alt_9847, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, G, frontier, level, level_idx, unvisited, _frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1))
                _frontier_use_dense_9836 = glam_release!(_frontier_use_dense_9836, glam_args)
                __frontier_alt_9831_stored_9842 = glam_nnz(_frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, 0)
                __frontier_alt_9831_stored_9843 = glam_nnz(_frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, 1)
                __frontier_alt_9831_size_9844 = glam_size(_frontier_alt_9831, 0)
                __frontier_alt_9831_size_9845 = glam_size(_frontier_alt_9831, 1)
                _frontier_use_dense_9836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_9846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_to_sparse_9846, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_ce22a06cd1a2498eb810da5b1693c422(__frontier_alt_9831_stored_9842, __frontier_alt_9831_stored_9843, __frontier_alt_9831_size_9844, __frontier_alt_9831_size_9845, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _frontier_use_dense_9836, _frontier_to_sparse_9846)
                __frontier_alt_9831_size_9844 = glam_release!(__frontier_alt_9831_size_9844, glam_args)
                __frontier_alt_9831_size_9845 = glam_release!(__frontier_alt_9831_size_9845, glam_args)
                __frontier_alt_9831_stored_9842 = glam_release!(__frontier_alt_9831_stored_9842, glam_args)
                __frontier_alt_9831_stored_9843 = glam_release!(__frontier_alt_9831_stored_9843, glam_args)
                if _frontier_to_sparse_9846[]
                    _frontier_to_sparse_9846 = glam_release!(_frontier_to_sparse_9846, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1), ))
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_5a4c70c3835245fa86513d4e0af29a76(__frontier_9810_alt_9847, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_use_dense_9836, G, level, level_idx, unvisited, frontier, finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1))
                else
                    _frontier_to_sparse_9846 = glam_release!(_frontier_to_sparse_9846, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1), ))
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_5a4c70c3835245fa86513d4e0af29a76(__frontier_9810_alt_9847, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_use_dense_9836, G, level, level_idx, unvisited, frontier, finch_size(__frontier_9810_alt_9847, 0), finch_size(__frontier_9810_alt_9847, 1))
            end
        else
            __frontier_9810_stored_9839 = glam_dimension_size(_frontier_9810, 0)
            __frontier_9810_stored_9840 = glam_dimension_size(_frontier_9810, 1)
            _frontier_est_9841 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_9836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_18b519615988441a8d1e49db6ba31c24(__frontier_9810_stored_9839, __frontier_9810_stored_9840, __frontier_alt_9831_size_9837, __frontier_alt_9831_size_9838, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _frontier_est_9841, _frontier_use_dense_9836)
            __frontier_9810_stored_9839 = glam_release!(__frontier_9810_stored_9839, glam_args)
            __frontier_9810_stored_9840 = glam_release!(__frontier_9810_stored_9840, glam_args)
            __frontier_alt_9831_size_9837 = glam_release!(__frontier_alt_9831_size_9837, glam_args)
            __frontier_alt_9831_size_9838 = glam_release!(__frontier_alt_9831_size_9838, glam_args)
            _frontier_est_9841 = glam_release!(_frontier_est_9841, glam_args)
            if _frontier_use_dense_9836[]
                __frontier_alt_9831_nnz_count_9835 = glam_release!(__frontier_alt_9831_nnz_count_9835, glam_args)
                _frontier_alt_9831 = glam_release!(_frontier_alt_9831, glam_args)
                _frontier_alt_9831 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_9810, 0), finch_size(_frontier_9810, 1), ))
                __frontier_alt_9831_nnz_count_9835 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, __frontier_alt_9831_nnz_count_9835, ) = kernel_414529fbbd084976b5459fc71a6f91f0(_frontier_9810, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, G, frontier, level, level_idx, unvisited, _frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, finch_size(_frontier_9810, 0), finch_size(_frontier_9810, 1))
                _frontier_use_dense_9836 = glam_release!(_frontier_use_dense_9836, glam_args)
                __frontier_alt_9831_stored_9842 = glam_nnz(_frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, 0)
                __frontier_alt_9831_stored_9843 = glam_nnz(_frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, 1)
                __frontier_alt_9831_size_9844 = glam_size(_frontier_alt_9831, 0)
                __frontier_alt_9831_size_9845 = glam_size(_frontier_alt_9831, 1)
                _frontier_use_dense_9836 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_9846 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_to_sparse_9846, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_ce22a06cd1a2498eb810da5b1693c422(__frontier_alt_9831_stored_9842, __frontier_alt_9831_stored_9843, __frontier_alt_9831_size_9844, __frontier_alt_9831_size_9845, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, level_idx, unvisited, _frontier_use_dense_9836, _frontier_to_sparse_9846)
                __frontier_alt_9831_size_9844 = glam_release!(__frontier_alt_9831_size_9844, glam_args)
                __frontier_alt_9831_size_9845 = glam_release!(__frontier_alt_9831_size_9845, glam_args)
                __frontier_alt_9831_stored_9842 = glam_release!(__frontier_alt_9831_stored_9842, glam_args)
                __frontier_alt_9831_stored_9843 = glam_release!(__frontier_alt_9831_stored_9843, glam_args)
                if _frontier_to_sparse_9846[]
                    _frontier_to_sparse_9846 = glam_release!(_frontier_to_sparse_9846, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_9831, 0), finch_size(_frontier_alt_9831, 1), ))
                    (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_23abf1a267e2451d9087864d4fd4baf2(_frontier_alt_9831, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_use_dense_9836, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_9831, 0), finch_size(_frontier_alt_9831, 1))
                else
                    _frontier_to_sparse_9846 = glam_release!(_frontier_to_sparse_9846, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_9810, 0), finch_size(_frontier_9810, 1), ))
                (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_e6608711bcec42dbb9716c589429f2b4(_frontier_9810, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_alt_9831, _frontier_use_dense_9836, G, level, level_idx, unvisited, frontier, finch_size(_frontier_9810, 0), finch_size(_frontier_9810, 1))
            end
        end
        _frontier_in_dense_9834 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_in_dense_9834, _frontier_use_dense_9836, G, frontier, level, level_idx, unvisited, ) = kernel_43f51e15f74443c4a6ed9736cd43cce3(_frontier_use_dense_9836, level_idx, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, G, frontier, level, unvisited, _frontier_in_dense_9834)
        if _frontier_use_dense_9836[]
            _frontier_use_dense_9836 = glam_release!(_frontier_use_dense_9836, glam_args)
            __frontier_alt_9831_stored_9918 = glam_nnz(_frontier_alt_9831, __frontier_alt_9831_nnz_count_9835, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_in_dense_9834, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_353d193be65d45b3963b6b06beac4ce9(__frontier_alt_9831_stored_9918, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_in_dense_9834, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_9831_stored_9918 = glam_release!(__frontier_alt_9831_stored_9918, glam_args)
        else
            _frontier_use_dense_9836 = glam_release!(_frontier_use_dense_9836, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_in_dense_9834, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_ecf15d42b6254d33a3fe07aadff8b806(frontier, __G_T_9817_stored_9826, __G_T_9817_stored_9875, __G_T_9817_stored_9905, __frontier_9810_alt_9847, __frontier_9810_in_dense_9850, _G_T_9817, _G_stored_9822, _G_stored_9859, _G_stored_9889, _frontier_9810, _frontier_alt_9831, _frontier_in_dense_9834, G, level, level_idx, unvisited, nonempty, finch_size(frontier, 0), finch_size(frontier, 1))
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_9810_alt_9847_nnz_count_9851 = glam_release!(___frontier_9810_alt_9847_nnz_count_9851, glam_args)
    __G_T_9817_stored_9826 = glam_release!(__G_T_9817_stored_9826, glam_args)
    __G_T_9817_stored_9875 = glam_release!(__G_T_9817_stored_9875, glam_args)
    __G_T_9817_stored_9905 = glam_release!(__G_T_9817_stored_9905, glam_args)
    __frontier_9810_alt_9847 = glam_release!(__frontier_9810_alt_9847, glam_args)
    __frontier_alt_9831_nnz_count_9835 = glam_release!(__frontier_alt_9831_nnz_count_9835, glam_args)
    _G_T_9817 = glam_release!(_G_T_9817, glam_args)
    _G_stored_9822 = glam_release!(_G_stored_9822, glam_args)
    _G_stored_9859 = glam_release!(_G_stored_9859, glam_args)
    _G_stored_9889 = glam_release!(_G_stored_9889, glam_args)
    _frontier_9810 = glam_release!(_frontier_9810, glam_args)
    _frontier_alt_9831 = glam_release!(_frontier_alt_9831, glam_args)
    _unvisited_nnz_count_9823 = glam_release!(_unvisited_nnz_count_9823, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_9834[]
        _frontier_in_dense_9834 = glam_release!(_frontier_in_dense_9834, glam_args)
    else
        _frontier_in_dense_9834 = glam_release!(_frontier_in_dense_9834, glam_args)
    end
    if __frontier_9810_in_dense_9850[]
        __frontier_9810_in_dense_9850 = glam_release!(__frontier_9810_in_dense_9850, glam_args)
    else
        __frontier_9810_in_dense_9850 = glam_release!(__frontier_9810_in_dense_9850, glam_args)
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
