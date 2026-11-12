module Glam_multi_source_bfs

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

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
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = 1
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_8bebf144ac7142ec96afa9324ad30bbd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 1
# arguments: #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8742 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#8735, #frontier_alt#8739, #frontier_in_dense#8742, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cf44ad4db0a145f2ad7a751a8256d83a(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8[] := false
        return v0,v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 2
# arguments: ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8742 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #frontier#8735, #frontier_alt#8739, #frontier_in_dense#8742, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_73759456e545459d96450183fe5b0cb6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 3
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #level_idx_local#8923 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#8735_alt#8755, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_a4c1d098a07144a1aff813bb81cc7197(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0
        v10[] := v2[]
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v1[v26,v25]
                    v0[v26,v25] |= (v27 * v10[])
                    v3[v26,v25] &= !(v27)
                end
            end
        end
        return v4,v5,v6,v7,v1,v8,v9,v0,v2,v3
    end
end)

# block kernel 4
# arguments: ##frontier_alt#8739_size#8763 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#8764 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8739_size#8765 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#8766 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#8768 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8735_alt#8755_size#8761 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8735_alt#8755_size#8762 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_est#8769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8735_use_dense#8760 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_use_dense#8760, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e5154fc768fe4ee59ba2f35b4533c8ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v18[] := (v17[] > (0.04 * (v6[] * v7[])))
        return v8,v18,v4,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 5
# arguments: #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#8735_alt#8755_nnz_count#8759 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#8735_alt#8755_nnz_count#8759_local#9060 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#8735_alt#8755, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited, ###frontier#8735_alt#8755_nnz_count#8759
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_575165b69de949d58b47ddb4d12f4140(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v9 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,false)
                        for v29 = 1:v15
                            v9[v29,v26] |= Finch.and(Finch.and(v28,v1[v29,v27]),v2[v29,v26])
                        end
                    end
                end
            end
        end
        v11 .= 0
        for v30 = 1:v12
            for v31 = 1:v15
                v11[] += !isequal(v9[v31,v30],false)
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v9,v3,v4,v5,v0,v1,v6,v7,v8,v2,v10
    end
end)

# block kernel 6
# arguments: ###frontier#8735_alt#8755_stored#8770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8735_alt#8755_stored#8771 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8735_alt#8755_size#8772 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8735_alt#8755_size#8773 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_use_dense#8760 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8735_to_sparse#8774 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_to_sparse#8774, ##frontier#8735_use_dense#8760, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cf0cc63981e64fe79b81c60ccd8b9ad8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v15,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 7
# arguments: ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_use_dense#8760 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_use_dense#8760, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_7b8c720c73f74ac1920f4b5b20fc7bae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 8
# arguments: #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_use_dense#8760 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_use_dense#8760, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_ea8539acf4ba4d7cbe97b577d6273b3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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

# block kernel 9
# arguments: ##frontier#8735_use_dense#8760 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0a93e28d7cb54abe86db50a388797709(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 10
# arguments: level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #level_idx_local#8964 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#8735_alt#8755, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_7d07656a17144717a29214f23c553077(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0
        v10[] := v2[]
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v1[v26,v25]
                    v0[v26,v25] |= (v27 * v10[])
                    v3[v26,v25] &= !(v27)
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v1,v0,v2,v3
    end
end)

# block kernel 11
# arguments: #frontier_stored#8778 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#8779 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#8780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#8781 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#8783 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8735_alt#8755_size#8776 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8735_alt#8755_size#8777 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_est#8784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8735_use_dense#8775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_use_dense#8775, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_798776d598c74465a3b1a98ba7a9f360(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v18[] := (v17[] > (0.04 * (v6[] * v7[])))
        return v8,v18,v9,v4,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 12
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ###frontier#8735_alt#8755_nnz_count#8759 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#8735_alt#8755_nnz_count#8759_local#9317 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#8735_alt#8755, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited, ###frontier#8735_alt#8755_nnz_count#8759
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_052beb19a50041bbbaaa24e2cb95cee6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v15)
        v9 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,false)
                        for v29 = 1:v15
                            v9[v29,v26] |= Finch.and(Finch.and(v28,v1[v29,v27]),v2[v29,v26])
                        end
                    end
                end
            end
        end
        v11 .= 0
        for v30 = 1:v12
            for v31 = 1:v15
                v11[] += !isequal(v9[v31,v30],false)
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v9,v3,v4,v5,v6,v1,v0,v7,v8,v2,v10
    end
end)

# block kernel 13
# arguments: ###frontier#8735_alt#8755_stored#8785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8735_alt#8755_stored#8786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#8735_alt#8755_size#8787 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#8735_alt#8755_size#8788 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_use_dense#8775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8735_to_sparse#8789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_to_sparse#8789, ##frontier#8735_use_dense#8775, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
# reuses kernel_cf0cc63981e64fe79b81c60ccd8b9ad8

# block kernel 14
# arguments: ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_use_dense#8775 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_use_dense#8775, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
# reuses kernel_7b8c720c73f74ac1920f4b5b20fc7bae

# block kernel 15
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_use_dense#8775 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_use_dense#8775, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_cc8012171e6046019902a90f082869f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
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

# block kernel 16
# arguments: ##frontier#8735_use_dense#8775 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited
# reuses kernel_0a93e28d7cb54abe86db50a388797709

# block kernel 17
# arguments: ##frontier#8735_stored#8747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8735_stored#8748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8739_size#8745 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8739_size#8746 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#8749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7e0b5746d454a75835f80765a153f15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v16[] := (v15[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14
    end
end)

# block kernel 18
# arguments: ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#8739_nnz_count#8743 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#8739_nnz_count#8743_local#9609 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited, ##frontier_alt#8739_nnz_count#8743
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_5213e796a32848a0b1d238acd23574f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v10 .= false
        v12 .= 0
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    v10[v28,v27] <<Finch.initwrite(false)>>= v29
                    v12[] += !isequal(v29,false)
                end
            end
        end
        v11 .= 0
        v11[] := v12[]
        return v0,v1,v2,v3,v4,v10,v5,v6,v7,v8,v9,v11
    end
end)

# block kernel 19
# arguments: ##frontier_alt#8739_stored#8750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8739_stored#8751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8739_size#8752 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8739_size#8753 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_to_sparse#8754, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2b8acc580e0b4f90bc1225b7b2ab8373(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v7,v8,v9,v16,v15,v10,v11,v12,v13,v14
    end
end)

# block kernel 20
# arguments: ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_3be6db678b344e548d95073fd9bd6770(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 21
# arguments: ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
# reuses kernel_3be6db678b344e548d95073fd9bd6770

# block kernel 22
# arguments: ##frontier#8735_stored#8747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8735_stored#8748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8739_size#8745 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8739_size#8746 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_est#8749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
# reuses kernel_b7e0b5746d454a75835f80765a153f15

# block kernel 23
# arguments: #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier_alt#8739_nnz_count#8743 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#8739_nnz_count#8743_local#9828 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, G, frontier, level, level_idx, unvisited, ##frontier_alt#8739_nnz_count#8743
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_91e449d3fdcd4c7caf667715002d79c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v10 .= false
        v12 .= 0
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    v10[v28,v27] <<Finch.initwrite(false)>>= v29
                    v12[] += !isequal(v29,false)
                end
            end
        end
        v11 .= 0
        v11[] := v12[]
        return v1,v2,v3,v4,v0,v10,v5,v6,v7,v8,v9,v11
    end
end)

# block kernel 24
# arguments: ##frontier_alt#8739_stored#8750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8739_stored#8751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#8739_size#8752 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#8739_size#8753 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#8754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_to_sparse#8754, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
# reuses kernel_2b8acc580e0b4f90bc1225b7b2ab8373

# block kernel 25
# arguments: #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_f9779a6fcd274041b0a7fd67c1f56735(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 26
# arguments: #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4256e4beefb84a34be55379ef1259e42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 27
# arguments: #frontier_use_dense#8744 :: FiberTensorFType(ElementLevelFType(fv=False)), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8742 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_in_dense#8742, #frontier_use_dense#8744, G, frontier, level, level_idx, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_75f2f066bfcf406a84abb5fde6adbf33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v1[] += 1
        return v2,v3,v4,v5,v6,v7,v12,v0,v8,v9,v10,v1,v11
    end
end)

# block kernel 28
# arguments: ##frontier_alt#8739_stored#8790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8742 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_in_dense#8742, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_222aa62399544c438aa38fecf9ec3f95(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v0[] > 0.0)
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13,v12
    end
end)

# block kernel 29
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_alt#8755 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#8735_in_dense#8758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#8767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#8782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#8735 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#8739 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_in_dense#8742 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), level :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0)))), level_idx :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#10001 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#8735_alt#8755, ##frontier#8735_in_dense#8758, #G_stored#8767, #G_stored#8782, #frontier#8735, #frontier_alt#8739, #frontier_in_dense#8742, G, frontier, level, level_idx, nonempty, unvisited
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0, Int64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Scalar{false, Bool}(false)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_e7ce855cc52a44a5aad9bb206cbb6783(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v28 = 1:v14
            for v29 = 1:v15
                v13[] |= v0[v29,v28]
            end
        end
        v12 .= false
        v12[] := v13[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v12,v11
    end
end)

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
    local nS0, nG0, level, unvisited, frontier, level_idx, nonempty, _init_arg_8736, _init_arg_8737, _frontier_8735, _init_arg_8740, _init_arg_8741, _frontier_alt_8739, __frontier_alt_8739_nnz_count_8743, _frontier_in_dense_8742, _init_arg_8756, _init_arg_8757, __frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _level_idx_local_8923, ___frontier_8735_alt_8755_size_8761, ___frontier_8735_alt_8755_size_8762, __frontier_alt_8739_size_8763, _unvisited_size_8764, __frontier_alt_8739_size_8765, _G_size_8766, _unvisited_size_8768, __frontier_8735_est_8769, __frontier_8735_use_dense_8760, ____frontier_8735_alt_8755_nnz_count_8759_local_9060, ___frontier_8735_alt_8755_stored_8770, ___frontier_8735_alt_8755_stored_8771, ___frontier_8735_alt_8755_size_8772, ___frontier_8735_alt_8755_size_8773, __frontier_8735_to_sparse_8774, _level_idx_local_8964, ___frontier_8735_alt_8755_size_8776, ___frontier_8735_alt_8755_size_8777, _frontier_stored_8778, _unvisited_size_8779, _frontier_stored_8780, _G_size_8781, _unvisited_size_8783, __frontier_8735_est_8784, __frontier_8735_use_dense_8775, ____frontier_8735_alt_8755_nnz_count_8759_local_9317, ___frontier_8735_alt_8755_stored_8785, ___frontier_8735_alt_8755_stored_8786, ___frontier_8735_alt_8755_size_8787, ___frontier_8735_alt_8755_size_8788, __frontier_8735_to_sparse_8789, __frontier_alt_8739_size_8745, __frontier_alt_8739_size_8746, __frontier_8735_stored_8747, __frontier_8735_stored_8748, _frontier_est_8749, _frontier_use_dense_8744, ___frontier_alt_8739_nnz_count_8743_local_9609, __frontier_alt_8739_stored_8750, __frontier_alt_8739_stored_8751, __frontier_alt_8739_size_8752, __frontier_alt_8739_size_8753, _frontier_to_sparse_8754, ___frontier_alt_8739_nnz_count_8743_local_9828, __frontier_alt_8739_stored_8790, _nonempty_local_10001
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
    (G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_8bebf144ac7142ec96afa9324ad30bbd(S, unvisited, G, level, frontier, level_idx, nonempty, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    _init_arg_8736 = glam_size(frontier, 0)
    _init_arg_8737 = glam_size(frontier, 1)
    _frontier_8735 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8736[]) * Int(_init_arg_8737[]))), Int(_init_arg_8737[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_8736[]) + 1)), zeros(Bool, Int(_init_arg_8736[]) * Int(_init_arg_8737[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_8736[])))
    _init_arg_8736 = glam_release!(_init_arg_8736, glam_args)
    _init_arg_8737 = glam_release!(_init_arg_8737, glam_args)
    _init_arg_8740 = glam_size(frontier, 0)
    _init_arg_8741 = glam_size(frontier, 1)
    _frontier_alt_8739 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8740[]) * Int(_init_arg_8741[]))), Int(_init_arg_8741[])), Int(_init_arg_8740[])))
    _init_arg_8740 = glam_release!(_init_arg_8740, glam_args)
    _init_arg_8741 = glam_release!(_init_arg_8741, glam_args)
    __frontier_alt_8739_nnz_count_8743 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_8742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_8735, _frontier_alt_8739, _frontier_in_dense_8742, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_cf44ad4db0a145f2ad7a751a8256d83a(_frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, nonempty, unvisited, _frontier_in_dense_8742)
    _init_arg_8756 = glam_size(_frontier_8735, 0)
    _init_arg_8757 = glam_size(_frontier_8735, 1)
    __frontier_8735_alt_8755 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_8756[]) * Int(_init_arg_8757[]))), Int(_init_arg_8757[])), Int(_init_arg_8756[])))
    _init_arg_8756 = glam_release!(_init_arg_8756, glam_args)
    _init_arg_8757 = glam_release!(_init_arg_8757, glam_args)
    ___frontier_8735_alt_8755_nnz_count_8759 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_8735_in_dense_8758 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _frontier_8735, _frontier_alt_8739, _frontier_in_dense_8742, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_73759456e545459d96450183fe5b0cb6(__frontier_8735_alt_8755, _frontier_8735, _frontier_alt_8739, _frontier_in_dense_8742, G, frontier, level, level_idx, nonempty, unvisited, __frontier_8735_in_dense_8758)
    _G_stored_8767 = glam_dimension_size(G, 1)
    _G_stored_8782 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        __frontier_8735_in_dense_8758 = glam_release!(__frontier_8735_in_dense_8758, glam_args)
        if _frontier_in_dense_8742[]
            _frontier_in_dense_8742 = glam_release!(_frontier_in_dense_8742, glam_args)
            _level_idx_local_8923 = Finch.Scalar{0, Int64}(0)
            (__frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_a4c1d098a07144a1aff813bb81cc7197(level, _frontier_alt_8739, level_idx, unvisited, __frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, G, frontier, _level_idx_local_8923, finch_size(level, 0), finch_size(level, 1))
            _level_idx_local_8923 = glam_release!(_level_idx_local_8923, glam_args)
            ___frontier_8735_alt_8755_size_8761 = glam_size(__frontier_8735_alt_8755, 0)
            ___frontier_8735_alt_8755_size_8762 = glam_size(__frontier_8735_alt_8755, 1)
            __frontier_alt_8739_size_8763 = glam_size(_frontier_alt_8739, 0)
            _unvisited_size_8764 = glam_size(unvisited, 0)
            __frontier_alt_8739_size_8765 = glam_size(_frontier_alt_8739, 1)
            _G_size_8766 = glam_size(G, 0)
            _unvisited_size_8768 = glam_size(unvisited, 1)
            __frontier_8735_est_8769 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_8735_use_dense_8760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8735_alt_8755, __frontier_8735_use_dense_8760, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_e5154fc768fe4ee59ba2f35b4533c8ae(__frontier_alt_8739_size_8763, _unvisited_size_8764, __frontier_alt_8739_size_8765, _G_size_8766, _G_stored_8767, _unvisited_size_8768, ___frontier_8735_alt_8755_size_8761, ___frontier_8735_alt_8755_size_8762, __frontier_8735_alt_8755, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, __frontier_8735_est_8769, __frontier_8735_use_dense_8760)
            ___frontier_8735_alt_8755_size_8761 = glam_release!(___frontier_8735_alt_8755_size_8761, glam_args)
            ___frontier_8735_alt_8755_size_8762 = glam_release!(___frontier_8735_alt_8755_size_8762, glam_args)
            __frontier_8735_est_8769 = glam_release!(__frontier_8735_est_8769, glam_args)
            __frontier_alt_8739_size_8763 = glam_release!(__frontier_alt_8739_size_8763, glam_args)
            __frontier_alt_8739_size_8765 = glam_release!(__frontier_alt_8739_size_8765, glam_args)
            _G_size_8766 = glam_release!(_G_size_8766, glam_args)
            _unvisited_size_8764 = glam_release!(_unvisited_size_8764, glam_args)
            _unvisited_size_8768 = glam_release!(_unvisited_size_8768, glam_args)
            if __frontier_8735_use_dense_8760[]
                ___frontier_8735_alt_8755_nnz_count_8759 = glam_release!(___frontier_8735_alt_8755_nnz_count_8759, glam_args)
                __frontier_8735_alt_8755 = glam_release!(__frontier_8735_alt_8755, glam_args)
                __frontier_8735_alt_8755 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_alt_8739, 0), finch_size(G, 1), ))
                ___frontier_8735_alt_8755_nnz_count_8759 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ____frontier_8735_alt_8755_nnz_count_8759_local_9060 = Finch.Scalar{0, Int64}(0)
                (__frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ___frontier_8735_alt_8755_nnz_count_8759, ) = kernel_575165b69de949d58b47ddb4d12f4140(_frontier_alt_8739, G, unvisited, _G_stored_8767, _G_stored_8782, _frontier_8735, frontier, level, level_idx, __frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, ____frontier_8735_alt_8755_nnz_count_8759_local_9060, finch_size(_frontier_alt_8739, 0), finch_size(_frontier_alt_8739, 1), finch_size(G, 1))
                ____frontier_8735_alt_8755_nnz_count_8759_local_9060 = glam_release!(____frontier_8735_alt_8755_nnz_count_8759_local_9060, glam_args)
                __frontier_8735_use_dense_8760 = glam_release!(__frontier_8735_use_dense_8760, glam_args)
                ___frontier_8735_alt_8755_stored_8770 = glam_nnz(__frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, 0)
                ___frontier_8735_alt_8755_stored_8771 = glam_nnz(__frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, 1)
                ___frontier_8735_alt_8755_size_8772 = glam_size(__frontier_8735_alt_8755, 0)
                ___frontier_8735_alt_8755_size_8773 = glam_size(__frontier_8735_alt_8755, 1)
                __frontier_8735_use_dense_8760 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_8735_to_sparse_8774 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8735_alt_8755, __frontier_8735_to_sparse_8774, __frontier_8735_use_dense_8760, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_cf0cc63981e64fe79b81c60ccd8b9ad8(___frontier_8735_alt_8755_stored_8770, ___frontier_8735_alt_8755_stored_8771, ___frontier_8735_alt_8755_size_8772, ___frontier_8735_alt_8755_size_8773, __frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, __frontier_8735_use_dense_8760, __frontier_8735_to_sparse_8774)
                ___frontier_8735_alt_8755_size_8772 = glam_release!(___frontier_8735_alt_8755_size_8772, glam_args)
                ___frontier_8735_alt_8755_size_8773 = glam_release!(___frontier_8735_alt_8755_size_8773, glam_args)
                ___frontier_8735_alt_8755_stored_8770 = glam_release!(___frontier_8735_alt_8755_stored_8770, glam_args)
                ___frontier_8735_alt_8755_stored_8771 = glam_release!(___frontier_8735_alt_8755_stored_8771, glam_args)
                if __frontier_8735_to_sparse_8774[]
                    __frontier_8735_to_sparse_8774 = glam_release!(__frontier_8735_to_sparse_8774, glam_args)
                    _frontier_8735 = glam_release!(_frontier_8735, glam_args)
                    _frontier_8735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1), ))
                    (__frontier_8735_alt_8755, __frontier_8735_use_dense_8760, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_7b8c720c73f74ac1920f4b5b20fc7bae(__frontier_8735_alt_8755, __frontier_8735_use_dense_8760, _G_stored_8767, _G_stored_8782, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, _frontier_8735, finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1))
                else
                    __frontier_8735_to_sparse_8774 = glam_release!(__frontier_8735_to_sparse_8774, glam_args)
                end
            else
                _frontier_8735 = glam_release!(_frontier_8735, glam_args)
                _frontier_8735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_8739, 0), finch_size(G, 1), ))
                (__frontier_8735_alt_8755, __frontier_8735_use_dense_8760, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_ea8539acf4ba4d7cbe97b577d6273b3f(_frontier_alt_8739, G, unvisited, __frontier_8735_alt_8755, __frontier_8735_use_dense_8760, _G_stored_8767, _G_stored_8782, frontier, level, level_idx, _frontier_8735, finch_size(_frontier_alt_8739, 0), finch_size(_frontier_alt_8739, 1), finch_size(G, 1))
            end
            __frontier_8735_in_dense_8758 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_0a93e28d7cb54abe86db50a388797709(__frontier_8735_use_dense_8760, __frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, __frontier_8735_in_dense_8758)
            __frontier_8735_use_dense_8760 = glam_release!(__frontier_8735_use_dense_8760, glam_args)
        else
            _frontier_in_dense_8742 = glam_release!(_frontier_in_dense_8742, glam_args)
            _level_idx_local_8964 = Finch.Scalar{0, Int64}(0)
            (__frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_7d07656a17144717a29214f23c553077(level, frontier, level_idx, unvisited, __frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, _level_idx_local_8964, finch_size(level, 0), finch_size(level, 1))
            _level_idx_local_8964 = glam_release!(_level_idx_local_8964, glam_args)
            ___frontier_8735_alt_8755_size_8776 = glam_size(__frontier_8735_alt_8755, 0)
            ___frontier_8735_alt_8755_size_8777 = glam_size(__frontier_8735_alt_8755, 1)
            _frontier_stored_8778 = glam_dimension_size(frontier, 0)
            _unvisited_size_8779 = glam_size(unvisited, 0)
            _frontier_stored_8780 = glam_dimension_size(frontier, 1)
            _G_size_8781 = glam_size(G, 0)
            _unvisited_size_8783 = glam_size(unvisited, 1)
            __frontier_8735_est_8784 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __frontier_8735_use_dense_8775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8735_alt_8755, __frontier_8735_use_dense_8775, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_798776d598c74465a3b1a98ba7a9f360(_frontier_stored_8778, _unvisited_size_8779, _frontier_stored_8780, _G_size_8781, _G_stored_8782, _unvisited_size_8783, ___frontier_8735_alt_8755_size_8776, ___frontier_8735_alt_8755_size_8777, __frontier_8735_alt_8755, _G_stored_8767, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, __frontier_8735_est_8784, __frontier_8735_use_dense_8775)
            ___frontier_8735_alt_8755_size_8776 = glam_release!(___frontier_8735_alt_8755_size_8776, glam_args)
            ___frontier_8735_alt_8755_size_8777 = glam_release!(___frontier_8735_alt_8755_size_8777, glam_args)
            __frontier_8735_est_8784 = glam_release!(__frontier_8735_est_8784, glam_args)
            _G_size_8781 = glam_release!(_G_size_8781, glam_args)
            _frontier_stored_8778 = glam_release!(_frontier_stored_8778, glam_args)
            _frontier_stored_8780 = glam_release!(_frontier_stored_8780, glam_args)
            _unvisited_size_8779 = glam_release!(_unvisited_size_8779, glam_args)
            _unvisited_size_8783 = glam_release!(_unvisited_size_8783, glam_args)
            if __frontier_8735_use_dense_8775[]
                ___frontier_8735_alt_8755_nnz_count_8759 = glam_release!(___frontier_8735_alt_8755_nnz_count_8759, glam_args)
                __frontier_8735_alt_8755 = glam_release!(__frontier_8735_alt_8755, glam_args)
                __frontier_8735_alt_8755 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(frontier, 0), finch_size(G, 1), ))
                ___frontier_8735_alt_8755_nnz_count_8759 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ____frontier_8735_alt_8755_nnz_count_8759_local_9317 = Finch.Scalar{0, Int64}(0)
                (__frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ___frontier_8735_alt_8755_nnz_count_8759, ) = kernel_052beb19a50041bbbaaa24e2cb95cee6(frontier, G, unvisited, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, level, level_idx, __frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, ____frontier_8735_alt_8755_nnz_count_8759_local_9317, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                ____frontier_8735_alt_8755_nnz_count_8759_local_9317 = glam_release!(____frontier_8735_alt_8755_nnz_count_8759_local_9317, glam_args)
                __frontier_8735_use_dense_8775 = glam_release!(__frontier_8735_use_dense_8775, glam_args)
                ___frontier_8735_alt_8755_stored_8785 = glam_nnz(__frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, 0)
                ___frontier_8735_alt_8755_stored_8786 = glam_nnz(__frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, 1)
                ___frontier_8735_alt_8755_size_8787 = glam_size(__frontier_8735_alt_8755, 0)
                ___frontier_8735_alt_8755_size_8788 = glam_size(__frontier_8735_alt_8755, 1)
                __frontier_8735_use_dense_8775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __frontier_8735_to_sparse_8789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8735_alt_8755, __frontier_8735_to_sparse_8789, __frontier_8735_use_dense_8775, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_cf0cc63981e64fe79b81c60ccd8b9ad8(___frontier_8735_alt_8755_stored_8785, ___frontier_8735_alt_8755_stored_8786, ___frontier_8735_alt_8755_size_8787, ___frontier_8735_alt_8755_size_8788, __frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, __frontier_8735_use_dense_8775, __frontier_8735_to_sparse_8789)
                ___frontier_8735_alt_8755_size_8787 = glam_release!(___frontier_8735_alt_8755_size_8787, glam_args)
                ___frontier_8735_alt_8755_size_8788 = glam_release!(___frontier_8735_alt_8755_size_8788, glam_args)
                ___frontier_8735_alt_8755_stored_8785 = glam_release!(___frontier_8735_alt_8755_stored_8785, glam_args)
                ___frontier_8735_alt_8755_stored_8786 = glam_release!(___frontier_8735_alt_8755_stored_8786, glam_args)
                if __frontier_8735_to_sparse_8789[]
                    __frontier_8735_to_sparse_8789 = glam_release!(__frontier_8735_to_sparse_8789, glam_args)
                    _frontier_8735 = glam_release!(_frontier_8735, glam_args)
                    _frontier_8735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1), ))
                    (__frontier_8735_alt_8755, __frontier_8735_use_dense_8775, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_7b8c720c73f74ac1920f4b5b20fc7bae(__frontier_8735_alt_8755, __frontier_8735_use_dense_8775, _G_stored_8767, _G_stored_8782, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, _frontier_8735, finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1))
                else
                    __frontier_8735_to_sparse_8789 = glam_release!(__frontier_8735_to_sparse_8789, glam_args)
                end
            else
                _frontier_8735 = glam_release!(_frontier_8735, glam_args)
                _frontier_8735 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                (__frontier_8735_alt_8755, __frontier_8735_use_dense_8775, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_cc8012171e6046019902a90f082869f1(frontier, G, unvisited, __frontier_8735_alt_8755, __frontier_8735_use_dense_8775, _G_stored_8767, _G_stored_8782, _frontier_alt_8739, level, level_idx, _frontier_8735, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
            end
            __frontier_8735_in_dense_8758 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, ) = kernel_0a93e28d7cb54abe86db50a388797709(__frontier_8735_use_dense_8775, __frontier_8735_alt_8755, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, __frontier_8735_in_dense_8758)
            __frontier_8735_use_dense_8775 = glam_release!(__frontier_8735_use_dense_8775, glam_args)
        end
        __frontier_alt_8739_size_8745 = glam_size(_frontier_alt_8739, 0)
        __frontier_alt_8739_size_8746 = glam_size(_frontier_alt_8739, 1)
        if __frontier_8735_in_dense_8758[]
            __frontier_8735_stored_8747 = glam_nnz(__frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, 0)
            __frontier_8735_stored_8748 = glam_nnz(__frontier_8735_alt_8755, ___frontier_8735_alt_8755_nnz_count_8759, 1)
            _frontier_est_8749 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_8744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_b7e0b5746d454a75835f80765a153f15(__frontier_8735_stored_8747, __frontier_8735_stored_8748, __frontier_alt_8739_size_8745, __frontier_alt_8739_size_8746, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, _frontier_est_8749, _frontier_use_dense_8744)
            __frontier_8735_stored_8747 = glam_release!(__frontier_8735_stored_8747, glam_args)
            __frontier_8735_stored_8748 = glam_release!(__frontier_8735_stored_8748, glam_args)
            __frontier_alt_8739_size_8745 = glam_release!(__frontier_alt_8739_size_8745, glam_args)
            __frontier_alt_8739_size_8746 = glam_release!(__frontier_alt_8739_size_8746, glam_args)
            _frontier_est_8749 = glam_release!(_frontier_est_8749, glam_args)
            if _frontier_use_dense_8744[]
                __frontier_alt_8739_nnz_count_8743 = glam_release!(__frontier_alt_8739_nnz_count_8743, glam_args)
                _frontier_alt_8739 = glam_release!(_frontier_alt_8739, glam_args)
                _frontier_alt_8739 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1), ))
                __frontier_alt_8739_nnz_count_8743 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_8739_nnz_count_8743_local_9609 = Finch.Scalar{0, Int64}(0)
                (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, __frontier_alt_8739_nnz_count_8743, ) = kernel_5213e796a32848a0b1d238acd23574f3(__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, G, frontier, level, level_idx, unvisited, _frontier_alt_8739, __frontier_alt_8739_nnz_count_8743, ___frontier_alt_8739_nnz_count_8743_local_9609, finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1))
                ___frontier_alt_8739_nnz_count_8743_local_9609 = glam_release!(___frontier_alt_8739_nnz_count_8743_local_9609, glam_args)
                _frontier_use_dense_8744 = glam_release!(_frontier_use_dense_8744, glam_args)
                __frontier_alt_8739_stored_8750 = glam_nnz(_frontier_alt_8739, __frontier_alt_8739_nnz_count_8743, 0)
                __frontier_alt_8739_stored_8751 = glam_nnz(_frontier_alt_8739, __frontier_alt_8739_nnz_count_8743, 1)
                __frontier_alt_8739_size_8752 = glam_size(_frontier_alt_8739, 0)
                __frontier_alt_8739_size_8753 = glam_size(_frontier_alt_8739, 1)
                _frontier_use_dense_8744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_8754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_to_sparse_8754, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_2b8acc580e0b4f90bc1225b7b2ab8373(__frontier_alt_8739_stored_8750, __frontier_alt_8739_stored_8751, __frontier_alt_8739_size_8752, __frontier_alt_8739_size_8753, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, _frontier_use_dense_8744, _frontier_to_sparse_8754)
                __frontier_alt_8739_size_8752 = glam_release!(__frontier_alt_8739_size_8752, glam_args)
                __frontier_alt_8739_size_8753 = glam_release!(__frontier_alt_8739_size_8753, glam_args)
                __frontier_alt_8739_stored_8750 = glam_release!(__frontier_alt_8739_stored_8750, glam_args)
                __frontier_alt_8739_stored_8751 = glam_release!(__frontier_alt_8739_stored_8751, glam_args)
                if _frontier_to_sparse_8754[]
                    _frontier_to_sparse_8754 = glam_release!(_frontier_to_sparse_8754, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1), ))
                    (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_3be6db678b344e548d95073fd9bd6770(__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_use_dense_8744, G, level, level_idx, unvisited, frontier, finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1))
                else
                    _frontier_to_sparse_8754 = glam_release!(_frontier_to_sparse_8754, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1), ))
                (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_3be6db678b344e548d95073fd9bd6770(__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_use_dense_8744, G, level, level_idx, unvisited, frontier, finch_size(__frontier_8735_alt_8755, 0), finch_size(__frontier_8735_alt_8755, 1))
            end
        else
            __frontier_8735_stored_8747 = glam_dimension_size(_frontier_8735, 0)
            __frontier_8735_stored_8748 = glam_dimension_size(_frontier_8735, 1)
            _frontier_est_8749 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_8744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_b7e0b5746d454a75835f80765a153f15(__frontier_8735_stored_8747, __frontier_8735_stored_8748, __frontier_alt_8739_size_8745, __frontier_alt_8739_size_8746, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, _frontier_est_8749, _frontier_use_dense_8744)
            __frontier_8735_stored_8747 = glam_release!(__frontier_8735_stored_8747, glam_args)
            __frontier_8735_stored_8748 = glam_release!(__frontier_8735_stored_8748, glam_args)
            __frontier_alt_8739_size_8745 = glam_release!(__frontier_alt_8739_size_8745, glam_args)
            __frontier_alt_8739_size_8746 = glam_release!(__frontier_alt_8739_size_8746, glam_args)
            _frontier_est_8749 = glam_release!(_frontier_est_8749, glam_args)
            if _frontier_use_dense_8744[]
                __frontier_alt_8739_nnz_count_8743 = glam_release!(__frontier_alt_8739_nnz_count_8743, glam_args)
                _frontier_alt_8739 = glam_release!(_frontier_alt_8739, glam_args)
                _frontier_alt_8739 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_frontier_8735, 0), finch_size(_frontier_8735, 1), ))
                __frontier_alt_8739_nnz_count_8743 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_8739_nnz_count_8743_local_9828 = Finch.Scalar{0, Int64}(0)
                (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, __frontier_alt_8739_nnz_count_8743, ) = kernel_91e449d3fdcd4c7caf667715002d79c2(_frontier_8735, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, G, frontier, level, level_idx, unvisited, _frontier_alt_8739, __frontier_alt_8739_nnz_count_8743, ___frontier_alt_8739_nnz_count_8743_local_9828, finch_size(_frontier_8735, 0), finch_size(_frontier_8735, 1))
                ___frontier_alt_8739_nnz_count_8743_local_9828 = glam_release!(___frontier_alt_8739_nnz_count_8743_local_9828, glam_args)
                _frontier_use_dense_8744 = glam_release!(_frontier_use_dense_8744, glam_args)
                __frontier_alt_8739_stored_8750 = glam_nnz(_frontier_alt_8739, __frontier_alt_8739_nnz_count_8743, 0)
                __frontier_alt_8739_stored_8751 = glam_nnz(_frontier_alt_8739, __frontier_alt_8739_nnz_count_8743, 1)
                __frontier_alt_8739_size_8752 = glam_size(_frontier_alt_8739, 0)
                __frontier_alt_8739_size_8753 = glam_size(_frontier_alt_8739, 1)
                _frontier_use_dense_8744 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_8754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_to_sparse_8754, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_2b8acc580e0b4f90bc1225b7b2ab8373(__frontier_alt_8739_stored_8750, __frontier_alt_8739_stored_8751, __frontier_alt_8739_size_8752, __frontier_alt_8739_size_8753, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, level_idx, unvisited, _frontier_use_dense_8744, _frontier_to_sparse_8754)
                __frontier_alt_8739_size_8752 = glam_release!(__frontier_alt_8739_size_8752, glam_args)
                __frontier_alt_8739_size_8753 = glam_release!(__frontier_alt_8739_size_8753, glam_args)
                __frontier_alt_8739_stored_8750 = glam_release!(__frontier_alt_8739_stored_8750, glam_args)
                __frontier_alt_8739_stored_8751 = glam_release!(__frontier_alt_8739_stored_8751, glam_args)
                if _frontier_to_sparse_8754[]
                    _frontier_to_sparse_8754 = glam_release!(_frontier_to_sparse_8754, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_8739, 0), finch_size(_frontier_alt_8739, 1), ))
                    (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_f9779a6fcd274041b0a7fd67c1f56735(_frontier_alt_8739, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_use_dense_8744, G, level, level_idx, unvisited, frontier, finch_size(_frontier_alt_8739, 0), finch_size(_frontier_alt_8739, 1))
                else
                    _frontier_to_sparse_8754 = glam_release!(_frontier_to_sparse_8754, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_8735, 0), finch_size(_frontier_8735, 1), ))
                (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_4256e4beefb84a34be55379ef1259e42(_frontier_8735, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_alt_8739, _frontier_use_dense_8744, G, level, level_idx, unvisited, frontier, finch_size(_frontier_8735, 0), finch_size(_frontier_8735, 1))
            end
        end
        _frontier_in_dense_8742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_in_dense_8742, _frontier_use_dense_8744, G, frontier, level, level_idx, unvisited, ) = kernel_75f2f066bfcf406a84abb5fde6adbf33(_frontier_use_dense_8744, level_idx, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, G, frontier, level, unvisited, _frontier_in_dense_8742)
        if _frontier_use_dense_8744[]
            _frontier_use_dense_8744 = glam_release!(_frontier_use_dense_8744, glam_args)
            __frontier_alt_8739_stored_8790 = glam_nnz(_frontier_alt_8739, __frontier_alt_8739_nnz_count_8743, 1)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_in_dense_8742, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_222aa62399544c438aa38fecf9ec3f95(__frontier_alt_8739_stored_8790, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_in_dense_8742, G, frontier, level, level_idx, unvisited, nonempty)
            __frontier_alt_8739_stored_8790 = glam_release!(__frontier_alt_8739_stored_8790, glam_args)
        else
            _frontier_use_dense_8744 = glam_release!(_frontier_use_dense_8744, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_10001 = Finch.Scalar{false, Bool}(false)
            (__frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_in_dense_8742, G, frontier, level, level_idx, nonempty, unvisited, ) = kernel_e7ce855cc52a44a5aad9bb206cbb6783(frontier, __frontier_8735_alt_8755, __frontier_8735_in_dense_8758, _G_stored_8767, _G_stored_8782, _frontier_8735, _frontier_alt_8739, _frontier_in_dense_8742, G, level, level_idx, unvisited, nonempty, _nonempty_local_10001, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_10001 = glam_release!(_nonempty_local_10001, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_8735_alt_8755_nnz_count_8759 = glam_release!(___frontier_8735_alt_8755_nnz_count_8759, glam_args)
    __frontier_8735_alt_8755 = glam_release!(__frontier_8735_alt_8755, glam_args)
    __frontier_alt_8739_nnz_count_8743 = glam_release!(__frontier_alt_8739_nnz_count_8743, glam_args)
    _G_stored_8767 = glam_release!(_G_stored_8767, glam_args)
    _G_stored_8782 = glam_release!(_G_stored_8782, glam_args)
    _frontier_8735 = glam_release!(_frontier_8735, glam_args)
    _frontier_alt_8739 = glam_release!(_frontier_alt_8739, glam_args)
    frontier = glam_release!(frontier, glam_args)
    level_idx = glam_release!(level_idx, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_8742[]
        _frontier_in_dense_8742 = glam_release!(_frontier_in_dense_8742, glam_args)
    else
        _frontier_in_dense_8742 = glam_release!(_frontier_in_dense_8742, glam_args)
    end
    if __frontier_8735_in_dense_8758[]
        __frontier_8735_in_dense_8758 = glam_release!(__frontier_8735_in_dense_8758, glam_args)
    else
        __frontier_8735_in_dense_8758 = glam_release!(__frontier_8735_in_dense_8758, glam_args)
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
