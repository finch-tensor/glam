module Glam_betweenness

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#31599 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#31599_local#31862 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#31599
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_a27ceba2b6b941fd94ba247bce13547f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
        v9 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v0[v34,v33]
                    if !isequal(ifelse(v35,1.0,0.0),0.0)
                        v9[v34,v33] <<Finch.initwrite(0.0)>>= ifelse(v35,1.0,0.0)
                    end
                end
            end
        end
        v1 .= 0.0
        v13 .= 0
        for v36 = 1:v18
            for v37 = 1:v19
                v2[v37,v36] := true
                v13[] += !isequal(true,false)
            end
        end
        v10[] := 0
        v11[] := true
        v12 .= 0
        v12[] := v13[]
        return v3,v4,v5,v6,v10,v9,v7,v11,v1,v2,v8,v12
    end
end)

# block kernel 1
# arguments: ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#31582 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, #G_T#31566, #G_stored#31571, #frontier#31555, #frontier_alt#31579, #frontier_in_dense#31582, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a463b9acfe8e45cd94865d9f18081d24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 2
# arguments: ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#31582 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, #G_T#31566, #G_stored#31571, #frontier#31555, #frontier_alt#31579, #frontier_in_dense#31582, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7c10b84f3e254632b3b269a0d7dd62e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 3
# arguments: ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#31582 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #frontier#31555, #frontier_alt#31579, #frontier_in_dense#31582, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_51482f8354e34ac8ad2c68deed04d75a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#31582 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_in_dense#31582, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_c7f1b3a958754f969ce06e0122805400(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#31562 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#31562_local#32220 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_595443d14297483fb31c9945705e59c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0
        v27[] := v26[]
        for v55 = 1:v28
            for v56 = 1:v29
                v0[v56,v55] += v1[v56,v55]
            end
        end
        v27[] := (v2[] - 1)
        for v57 = 1:v28
            for v58 = 1:v29
                let v59 = v1[v58,v57]
                    if !isequal((v59 > 0.0),false)
                        v3[v58,v57,identity(v27[] + 1)] <<Finch.initwrite(false)>>= (v59 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v1,v17,v18,v19,v3,v20,v21,v2,v22,v23,v0,v24,v25
    end
end)

# block kernel 6
# arguments: #unvisited_stored#31603 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#31601 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#31602 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#31605 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4516627119e546a785f2703d8745e3c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#31599 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#32481 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#32481_local#32567 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#31599
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_912ac5f213aa4288b1c5dbe253c15ef6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0
        for v55 = 1:v28
            for v56 = 1:v29
                v27[] += Finch.and(v0[v56,v55],!(isequal(v1[v56,v55],0.0)))
            end
        end
        v25[] += -(v27[])
        for v57 = 1:v28
            for v58 = 1:v29
                v0[v58,v57] &= isequal(v1[v58,v57],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v25
    end
end)

# block kernel 8
# arguments: #unvisited_stored#31606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#31608 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#31609 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#31610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_to_sparse#31610, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3573ac0469634fb7b685da660750508a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_248071204d074d6fb3e67420a7d7df3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= false
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v0[v54,v53]
                    if !isequal(v55,false)
                        v25[v54,v53] <<Finch.initwrite(false)>>= v55
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v25,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24
    end
end)

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_02708726c3c447918a6521e5868eda22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= false
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v1[v54,v53]
                    let v56 = v0[v54,v53]
                        if !isequal(Finch.and(v56,isequal(v55,0.0)),false)
                            v25[v54,v53] <<Finch.initwrite(false)>>= Finch.and(v56,isequal(v55,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v25,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24
    end
end)

# block kernel 11
# arguments: ##unvisited_alt#31595_stored#31613 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#31595_stored#31614 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#31611 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#31612 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#31615 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4516627119e546a785f2703d8745e3c6

# block kernel 12
# arguments: #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#31599 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#31599_local#32991 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#31599
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_449222de73b944779a0977e18849cd55(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v24 .= false
        v26 .= 0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v1[v55,v54]
                    let v57 = v0[v55,v54]
                        v24[v55,v54] <<Finch.initwrite(false)>>= Finch.and(v57,isequal(v56,0.0))
                        v26[] += !isequal(Finch.and(v57,isequal(v56,0.0)),false)
                    end
                end
            end
        end
        v25 .= 0
        v25[] := v26[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v24,v23,v25
    end
end)

# block kernel 13
# arguments: #unvisited_stored#31616 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#31618 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#31619 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#31620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_to_sparse#31620, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3573ac0469634fb7b685da660750508a

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_248071204d074d6fb3e67420a7d7df3f

# block kernel 15
# arguments: #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_532796af722341e2b4fb24c0e30d86a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#31600 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, #unvisited_use_dense#31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f82f463eebcc46de97f1c29212a7b4d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 17
# arguments: #frontier_stored#31567 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#31569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#31570 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_size#31573 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#31575 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#31576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#31577 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#31578 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #push_pull_condition#31578, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4030df8e4ef94af3bf03008d47e5ed58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 18
# arguments: ##frontier_alt#31579_size#31651 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#31652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_size#31653 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#31654 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31649 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31650 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_est#31657 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31648 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31648, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f7986dd519fb4ba8ab4dcf91fffcfa76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 19
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#31555_alt#31643_nnz_count#31647 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#31555_alt#31643_nnz_count#31647_local#33527 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#31555_alt#31643_nnz_count#31647
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_602f9b6be0844050b814d396966ba0c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
        v25 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    if !isequal(v57,0.0)
                        for v58 = 1:v31
                            v25[v58,v55] += ((v57 * v1[v58,v56]) * v2[v58,v55])
                        end
                    end
                end
            end
        end
        v27 .= 0
        for v59 = 1:v28
            for v60 = 1:v31
                v27[] += !isequal(v25[v60,v59],0.0)
            end
        end
        v26 .= 0
        v26[] := v27[]
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v1,v17,v18,v19,v20,v21,v22,v23,v2,v24,v26
    end
end)

# block kernel 20
# arguments: ###frontier#31555_alt#31643_stored#31658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_stored#31659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31660 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31661 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31648 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_to_sparse#31662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_to_sparse#31662, ##frontier#31555_use_dense#31648, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d785495acb0548e8a1ed75ae15c4bd0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

# block kernel 21
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31648 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31648, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_fcf8ddd8be6444a5b5c13480cd15273e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v26 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        v26[v55,v54] <<Finch.initwrite(0.0)>>= v56
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v26,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 22
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31648 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31648, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_bb44907723894c7fb9a2643fa902dd79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v26 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        for v57 = 1:v30
                            let v58 = v2[v57,v54]
                                let v59 = v1[v57,v55]
                                    if !isequal(((v56 * v59) * v58),0.0)
                                        v26[v57,v54] += ((v56 * v59) * v58)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v1,v18,v19,v20,v21,v22,v23,v24,v2,v25
    end
end)

# block kernel 23
# arguments: ##frontier#31555_use_dense#31648 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b587529a5e524ca5aacb0e9857d85e2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 24
# arguments: ##frontier_alt#31579_size#31666 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#31667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_size#31668 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#31669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_size#31670 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31664 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31665 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_est#31672 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31663 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31663, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a482f8ff661945e4a175ca1bd03fa821(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 25
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#31555_alt#31643_nnz_count#31647 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#33968 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#31555_alt#31643_nnz_count#31647_local#34055 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#31555_alt#31643_nnz_count#31647
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = Finch.Scalar{0, Int64}(0)
        v29 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_db532c41ee4544a5ba6cbe23e37ddb1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v25 .= 0.0
        v28 .= 0
        for v56 = 1:v29
            for v57 = 1:v31
                let v58 = v2[v57,v56]
                    if !isequal(v58,false)
                        v27 .= 0.0
                        for v59 = 1:v30
                            v27[] += ((v0[v59,v56] * v1[v59,v57]) * v58)
                        end
                        v25[v57,v56] += v27[]
                        v28[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        v26 .= 0
        v26[] := v28[]
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v2,v24,v26
    end
end)

# block kernel 26
# arguments: ###frontier#31555_alt#31643_stored#31673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_stored#31674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31675 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31676 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_to_sparse#31677 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_to_sparse#31677, ##frontier#31555_use_dense#31663, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d785495acb0548e8a1ed75ae15c4bd0d

# block kernel 27
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31663 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31663, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fcf8ddd8be6444a5b5c13480cd15273e

# block kernel 28
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31663 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#34058 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31663, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_1e83ee63e13040d98b03fc1c892b9027(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v30
                let v57 = v2[v56,v55]
                    if !isequal(v57,false)
                        v27 .= 0.0
                        for v58 = 1:v29
                            v27[] += ((v0[v58,v55] * v1[v58,v56]) * v57)
                        end
                        if !isequal(v27[],0.0)
                            v26[v56,v55] += v27[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v26,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v2,v25
    end
end)

# block kernel 29
# arguments: ##frontier#31555_use_dense#31663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b587529a5e524ca5aacb0e9857d85e2e

# block kernel 30
# arguments: #frontier_stored#31567 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#31569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#31570 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_size#31573 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#31575 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#31576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#31577 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#31578 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #push_pull_condition#31578, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4030df8e4ef94af3bf03008d47e5ed58

# block kernel 31
# arguments: ##frontier_alt#31579_size#31681 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#31595_size#31682 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#31579_size#31683 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#31684 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#31595_stored#31686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31679 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31680 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_est#31687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31678 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31678, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9c566a01ed3f4536b09e211faf2ce83d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 32
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#31555_alt#31643_nnz_count#31647 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#31555_alt#31643_nnz_count#31647_local#34684 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#31555_alt#31643_nnz_count#31647
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_07f739831f3f4c01b3f982f25765de76(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
        v25 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    if !isequal(v57,0.0)
                        for v58 = 1:v31
                            v25[v58,v55] += ((v57 * v1[v58,v56]) * v2[Finch.follow(v58),v55])
                        end
                    end
                end
            end
        end
        v27 .= 0
        for v59 = 1:v28
            for v60 = 1:v31
                v27[] += !isequal(v25[v60,v59],0.0)
            end
        end
        v26 .= 0
        v26[] := v27[]
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v0,v2,v15,v1,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26
    end
end)

# block kernel 33
# arguments: ###frontier#31555_alt#31643_stored#31688 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_stored#31689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31690 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31691 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31678 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_to_sparse#31692 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_to_sparse#31692, ##frontier#31555_use_dense#31678, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d785495acb0548e8a1ed75ae15c4bd0d

# block kernel 34
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31678 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31678, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fcf8ddd8be6444a5b5c13480cd15273e

# block kernel 35
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31678 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31678, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_bbc4e8e531474585bd14a3799ced0d95(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v26 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        for v57 = 1:v30
                            let v58 = v2[Finch.follow(v57),v54]
                                let v59 = v1[v57,v55]
                                    if !isequal(((v56 * v59) * v58),0.0)
                                        v26[v57,v54] += ((v56 * v59) * v58)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v2,v16,v1,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 36
# arguments: ##frontier#31555_use_dense#31678 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b587529a5e524ca5aacb0e9857d85e2e

# block kernel 37
# arguments: ##frontier_alt#31579_size#31696 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#31595_size#31697 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_size#31698 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#31595_stored#31699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_size#31700 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31694 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31695 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_est#31702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31693 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31693, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fb333b662e374e53b0d22202536d6f98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 38
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#31555_alt#31643_nnz_count#31647 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#35125 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#31555_alt#31643_nnz_count#31647_local#35212 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#31555_alt#31643_nnz_count#31647
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = Finch.Scalar{0, Int64}(0)
        v29 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_48a6483c1ffc4d36aa09e2f71c295c1c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v25 .= 0.0
        v28 .= 0
        for v56 = 1:v29
            for v57 = 1:v31
                let v58 = v2[v57,v56]
                    if !isequal(v58,false)
                        v27 .= 0.0
                        for v59 = 1:v30
                            v27[] += ((v0[v59,v56] * v1[v59,v57]) * v58)
                        end
                        v25[v57,v56] += v27[]
                        v28[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        v26 .= 0
        v26[] := v28[]
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v0,v2,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v26
    end
end)

# block kernel 39
# arguments: ###frontier#31555_alt#31643_stored#31703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_stored#31704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31705 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31706 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31693 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_to_sparse#31707 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_to_sparse#31707, ##frontier#31555_use_dense#31693, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d785495acb0548e8a1ed75ae15c4bd0d

# block kernel 40
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31693 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31693, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fcf8ddd8be6444a5b5c13480cd15273e

# block kernel 41
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31693 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#35215 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31693, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_d7134b7f6ccd44838208e66c50ff23ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v30
                let v57 = v2[v56,v55]
                    if !isequal(v57,false)
                        v27 .= 0.0
                        for v58 = 1:v29
                            v27[] += ((v0[v58,v55] * v1[v58,v56]) * v57)
                        end
                        if !isequal(v27[],0.0)
                            v26[v56,v55] += v27[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v26,v0,v2,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 42
# arguments: ##frontier#31555_use_dense#31693 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b587529a5e524ca5aacb0e9857d85e2e

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#31562 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#31562_local#32308 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_9dbad7930d134e65a3754b551a4c3abc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0
        v27[] := v26[]
        for v55 = 1:v28
            for v56 = 1:v29
                v0[v56,v55] += v1[v56,v55]
            end
        end
        v27[] := (v2[] - 1)
        for v57 = 1:v28
            for v58 = 1:v29
                let v59 = v1[v58,v57]
                    if !isequal((v59 > 0.0),false)
                        v3[v58,v57,identity(v27[] + 1)] <<Finch.initwrite(false)>>= (v59 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v3,v21,v22,v2,v1,v23,v0,v24,v25
    end
end)

# block kernel 44
# arguments: #unvisited_stored#31624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31625 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#31622 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#31623 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#31626 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4516627119e546a785f2703d8745e3c6

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#31599 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#35729 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#35729_local#35815 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#31599
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_8d4a612ebe064639bb0e1a6ff8282c3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0
        for v55 = 1:v28
            for v56 = 1:v29
                v27[] += Finch.and(v0[v56,v55],!(isequal(v1[v56,v55],0.0)))
            end
        end
        v25[] += -(v27[])
        for v57 = 1:v28
            for v58 = 1:v29
                v0[v58,v57] &= isequal(v1[v58,v57],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v1,v22,v23,v0,v24,v25
    end
end)

# block kernel 46
# arguments: #unvisited_stored#31627 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31628 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#31629 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#31630 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#31631 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_to_sparse#31631, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3573ac0469634fb7b685da660750508a

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_248071204d074d6fb3e67420a7d7df3f

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_7d0d72eef3d3432f8a8348cb1a56f73c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v25 .= false
        for v53 = 1:v26
            for v54 = 1:v27
                let v55 = v1[v54,v53]
                    let v56 = v0[v54,v53]
                        if !isequal(Finch.and(v56,isequal(v55,0.0)),false)
                            v25[v54,v53] <<Finch.initwrite(false)>>= Finch.and(v56,isequal(v55,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v25,v16,v17,v18,v19,v20,v21,v1,v22,v23,v0,v24
    end
end)

# block kernel 49
# arguments: ##unvisited_alt#31595_stored#31634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#31595_stored#31635 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#31632 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#31633 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#31636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4516627119e546a785f2703d8745e3c6

# block kernel 50
# arguments: #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#31599 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#31599_local#36239 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#31599
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Scalar{0, Int64}(0)
        v27 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_4f41fb418f4149199cdec8cb32a1f824(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v24 .= false
        v26 .= 0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v1[v55,v54]
                    let v57 = v0[v55,v54]
                        v24[v55,v54] <<Finch.initwrite(false)>>= Finch.and(v57,isequal(v56,0.0))
                        v26[] += !isequal(Finch.and(v57,isequal(v56,0.0)),false)
                    end
                end
            end
        end
        v25 .= 0
        v25[] := v26[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v1,v21,v22,v24,v23,v25
    end
end)

# block kernel 51
# arguments: #unvisited_stored#31637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31638 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#31639 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#31640 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#31641 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_to_sparse#31641, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3573ac0469634fb7b685da660750508a

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_248071204d074d6fb3e67420a7d7df3f

# block kernel 53
# arguments: #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_feb515727e7444488bb2afaa2fed2cac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21,v1,v22,v23,v24,v25
    end
end)

# block kernel 54
# arguments: #unvisited_use_dense#31621 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, #unvisited_use_dense#31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f82f463eebcc46de97f1c29212a7b4d0

# block kernel 55
# arguments: #frontier_stored#31567 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#31569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#31570 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_size#31573 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#31575 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#31576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#31577 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#31578 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #push_pull_condition#31578, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4030df8e4ef94af3bf03008d47e5ed58

# block kernel 56
# arguments: #frontier_stored#31711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31712 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#31713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#31714 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31709 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31710 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_est#31717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31708 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31708, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5e95e00f057b4ef4a75c457f49ff21cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#31555_alt#31643_nnz_count#31647 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#31555_alt#31643_nnz_count#31647_local#36775 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#31555_alt#31643_nnz_count#31647
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_c7d4c25b8038447f8cfde7efdfdb6c36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
        v25 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    if !isequal(v57,0.0)
                        for v58 = 1:v31
                            v25[v58,v55] += ((v57 * v1[v58,v56]) * v2[v58,v55])
                        end
                    end
                end
            end
        end
        v27 .= 0
        for v59 = 1:v28
            for v60 = 1:v31
                v27[] += !isequal(v25[v60,v59],0.0)
            end
        end
        v26 .= 0
        v26[] := v27[]
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v1,v18,v19,v20,v21,v0,v22,v23,v2,v24,v26
    end
end)

# block kernel 58
# arguments: ###frontier#31555_alt#31643_stored#31718 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_stored#31719 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31720 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31721 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31708 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_to_sparse#31722 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_to_sparse#31722, ##frontier#31555_use_dense#31708, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d785495acb0548e8a1ed75ae15c4bd0d

# block kernel 59
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31708 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31708, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fcf8ddd8be6444a5b5c13480cd15273e

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31708 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31708, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_81a77fdff18141b8afb32ce6d0811776(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v26 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        for v57 = 1:v30
                            let v58 = v2[v57,v54]
                                let v59 = v1[v57,v55]
                                    if !isequal(((v56 * v59) * v58),0.0)
                                        v26[v57,v54] += ((v56 * v59) * v58)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v16,v17,v18,v1,v19,v20,v21,v22,v0,v23,v24,v2,v25
    end
end)

# block kernel 61
# arguments: ##frontier#31555_use_dense#31708 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b587529a5e524ca5aacb0e9857d85e2e

# block kernel 62
# arguments: #frontier_stored#31726 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_size#31728 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#31729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#31730 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#31732 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31724 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31725 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_est#31733 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31723 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31723, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_00cb47f3210441ff9c60db29de00d06f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#31555_alt#31643_nnz_count#31647 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#37218 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#31555_alt#31643_nnz_count#31647_local#37305 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#31555_alt#31643_nnz_count#31647
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = Finch.Scalar{0, Int64}(0)
        v29 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_946d30898ab8437aa9994e0f33355d44(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v25 .= 0.0
        v28 .= 0
        for v56 = 1:v29
            for v57 = 1:v31
                let v58 = v2[v57,v56]
                    if !isequal(v58,false)
                        v27 .= 0.0
                        for v59 = 1:v30
                            v27[] += ((v0[Finch.follow(v59),v56] * v1[v59,v57]) * v58)
                        end
                        v25[v57,v56] += v27[]
                        v28[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        v26 .= 0
        v26[] := v28[]
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v2,v24,v26
    end
end)

# block kernel 64
# arguments: ###frontier#31555_alt#31643_stored#31734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_stored#31735 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31736 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31737 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31723 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_to_sparse#31738 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_to_sparse#31738, ##frontier#31555_use_dense#31723, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d785495acb0548e8a1ed75ae15c4bd0d

# block kernel 65
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31723 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31723, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fcf8ddd8be6444a5b5c13480cd15273e

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31723 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#37308 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31723, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_5f4cf8b7c9464766a4ff4451c8ff4d48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v30
                let v57 = v2[v56,v55]
                    if !isequal(v57,false)
                        v27 .= 0.0
                        for v58 = 1:v29
                            v27[] += ((v0[Finch.follow(v58),v55] * v1[v58,v56]) * v57)
                        end
                        if !isequal(v27[],0.0)
                            v26[v56,v55] += v27[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v26,v15,v16,v17,v18,v19,v20,v21,v22,v0,v23,v24,v2,v25
    end
end)

# block kernel 67
# arguments: ##frontier#31555_use_dense#31723 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b587529a5e524ca5aacb0e9857d85e2e

# block kernel 68
# arguments: #frontier_stored#31567 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#31569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#31570 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#31572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_size#31573 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#31575 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#31576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#31577 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#31578 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #push_pull_condition#31578, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4030df8e4ef94af3bf03008d47e5ed58

# block kernel 69
# arguments: #frontier_stored#31742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#31595_size#31743 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#31744 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#31745 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#31595_stored#31747 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31740 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31741 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_est#31748 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31739 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31739, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1ac96bcae06941bda100b3990d5cc9d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#31555_alt#31643_nnz_count#31647 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#31555_alt#31643_nnz_count#31647_local#37934 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#31555_alt#31643_nnz_count#31647
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_6542352a32bc4f8180344c4afe9a0dba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
        v25 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    if !isequal(v57,0.0)
                        for v58 = 1:v31
                            v25[v58,v55] += ((v57 * v1[v58,v56]) * v2[Finch.follow(v58),v55])
                        end
                    end
                end
            end
        end
        v27 .= 0
        for v59 = 1:v28
            for v60 = 1:v31
                v27[] += !isequal(v25[v60,v59],0.0)
            end
        end
        v26 .= 0
        v26[] := v27[]
        return v3,v4,v5,v6,v7,v25,v8,v9,v10,v11,v12,v13,v14,v15,v2,v16,v1,v17,v18,v19,v20,v0,v21,v22,v23,v24,v26
    end
end)

# block kernel 71
# arguments: ###frontier#31555_alt#31643_stored#31749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_stored#31750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31751 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31752 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31739 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_to_sparse#31753 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_to_sparse#31753, ##frontier#31555_use_dense#31739, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d785495acb0548e8a1ed75ae15c4bd0d

# block kernel 72
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31739 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31739, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fcf8ddd8be6444a5b5c13480cd15273e

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31739 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31739, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = 1
        v28 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_1b04ced963ed4e419c160eb4369a3a8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
        v26 .= 0.0
        for v54 = 1:v27
            for v55 = 1:v28
                let v56 = v0[v55,v54]
                    if !isequal(v56,0.0)
                        for v57 = 1:v30
                            let v58 = v2[Finch.follow(v57),v54]
                                let v59 = v1[v57,v55]
                                    if !isequal(((v56 * v59) * v58),0.0)
                                        v26[v57,v54] += ((v56 * v59) * v58)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v16,v2,v17,v1,v18,v19,v20,v21,v0,v22,v23,v24,v25
    end
end)

# block kernel 74
# arguments: ##frontier#31555_use_dense#31739 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b587529a5e524ca5aacb0e9857d85e2e

# block kernel 75
# arguments: #frontier_stored#31757 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#31595_size#31758 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_size#31759 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#31595_stored#31760 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#31761 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#31763 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31755 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31756 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_est#31764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31754 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31754, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v35 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_002361d29d254143b48f224624381b70(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#31555_alt#31643_nnz_count#31647 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#38377 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#31555_alt#31643_nnz_count#31647_local#38464 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#31555_alt#31643_nnz_count#31647
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = Finch.Scalar{0, Int64}(0)
        v29 = 1
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_3b789a5009be4999b1796fe0fc69cbc6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v25 .= 0.0
        v28 .= 0
        for v56 = 1:v29
            for v57 = 1:v31
                let v58 = v2[v57,v56]
                    if !isequal(v58,false)
                        v27 .= 0.0
                        for v59 = 1:v30
                            v27[] += ((v0[Finch.follow(v59),v56] * v1[v59,v57]) * v58)
                        end
                        v25[v57,v56] += v27[]
                        v28[] += !isequal(v27[],0.0)
                    end
                end
            end
        end
        v26 .= 0
        v26[] := v28[]
        return v3,v4,v5,v6,v7,v25,v1,v8,v9,v10,v11,v12,v13,v14,v2,v15,v16,v17,v18,v19,v20,v0,v21,v22,v23,v24,v26
    end
end)

# block kernel 77
# arguments: ###frontier#31555_alt#31643_stored#31765 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_stored#31766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#31555_alt#31643_size#31767 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#31555_alt#31643_size#31768 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31754 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_to_sparse#31769 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_to_sparse#31769, ##frontier#31555_use_dense#31754, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d785495acb0548e8a1ed75ae15c4bd0d

# block kernel 78
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_use_dense#31754 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31754, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fcf8ddd8be6444a5b5c13480cd15273e

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_use_dense#31754 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#38467 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_use_dense#31754, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.ShortCircuitScalar{0.0, Float64}()
        v28 = 1
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_57106cc6373947b2943c310eccbb6043(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v30
                let v57 = v2[v56,v55]
                    if !isequal(v57,false)
                        v27 .= 0.0
                        for v58 = 1:v29
                            v27[] += ((v0[Finch.follow(v58),v55] * v1[v58,v56]) * v57)
                        end
                        if !isequal(v27[],0.0)
                            v26[v56,v55] += v27[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v26,v15,v2,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25
    end
end)

# block kernel 80
# arguments: ##frontier#31555_use_dense#31754 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b587529a5e524ca5aacb0e9857d85e2e

# block kernel 81
# arguments: ##frontier#31555_stored#31587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_stored#31588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_size#31585 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#31579_size#31586 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#31589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_62f8f7d1a83f41ed92c3e87507241180(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 82
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#31579_nnz_count#31583 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#31579_nnz_count#31583_local#39074 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#31579_nnz_count#31583
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Scalar{0, Int64}(0)
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_a0be1bc470d64608a1873e65b4fadca1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        v28 .= 0
        for v56 = 1:v29
            for v57 = 1:v30
                let v58 = v0[v57,v56]
                    v26[v57,v56] <<Finch.initwrite(0.0)>>= v58
                    v28[] += !isequal(v58,0.0)
                end
            end
        end
        v27 .= 0
        v27[] := v28[]
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v26,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27
    end
end)

# block kernel 83
# arguments: ##frontier_alt#31579_stored#31590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_stored#31591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_size#31592 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#31579_size#31593 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#31594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_to_sparse#31594, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_80a7191d3a2e4bf9a7d157e3504bbbf1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 84
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_f34bb2b6612c466e94d9c61c239aed46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    if !isequal(v57,0.0)
                        v27[v56,v55] <<Finch.initwrite(0.0)>>= v57
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v27,v23,v24,v25,v26
    end
end)

# block kernel 85
# arguments: ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f34bb2b6612c466e94d9c61c239aed46

# block kernel 86
# arguments: ##frontier#31555_stored#31587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_stored#31588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_size#31585 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#31579_size#31586 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#31589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_62f8f7d1a83f41ed92c3e87507241180

# block kernel 87
# arguments: #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#31579_nnz_count#31583 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#31579_nnz_count#31583_local#39518 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#31579_nnz_count#31583
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v28 = Finch.Scalar{0, Int64}(0)
        v29 = 1
        v30 = 1
    Finch.@finch_kernel function kernel_75c7bb2098a24cda95869d802ec1eaf2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v26 .= 0.0
        v28 .= 0
        for v56 = 1:v29
            for v57 = 1:v30
                let v58 = v0[v57,v56]
                    v26[v57,v56] <<Finch.initwrite(0.0)>>= v58
                    v28[] += !isequal(v58,0.0)
                end
            end
        end
        v27 .= 0
        v27[] := v28[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v26,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v27
    end
end)

# block kernel 88
# arguments: ##frontier_alt#31579_stored#31590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_stored#31591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#31579_size#31592 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#31579_size#31593 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#31594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_to_sparse#31594, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_80a7191d3a2e4bf9a7d157e3504bbbf1

# block kernel 89
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_8230f45434194acdbe89a701e7d37f64(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    if !isequal(v57,0.0)
                        v27[v56,v55] <<Finch.initwrite(0.0)>>= v57
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v22,v27,v23,v24,v25,v26
    end
end)

# block kernel 90
# arguments: #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_6f754e322cf440848c04693b83756f60(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v27 .= 0.0
        for v55 = 1:v28
            for v56 = 1:v29
                let v57 = v0[v56,v55]
                    if !isequal(v57,0.0)
                        v27[v56,v55] <<Finch.initwrite(0.0)>>= v57
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20,v21,v22,v27,v23,v24,v25,v26
    end
end)

# block kernel 91
# arguments: #frontier_use_dense#31584 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#31582 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_in_dense#31582, #frontier_use_dense#31584, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b205d17700dc4bb9a214ff96b3b051e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 92
# arguments: #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#31582 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#39871 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_in_dense#31582, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Scalar{false, Bool}(false)
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_1bf6d4e0cdcd41f7be5f7a2d0dee4be1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v29 .= false
        for v57 = 1:v30
            for v58 = 1:v31
                v29[] |= (v0[v58,v57] > 0.0)
            end
        end
        v28 .= false
        v28[] := v29[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v28,v25,v26,v27
    end
end)

# block kernel 93
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#31566_stored#31574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31731 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#31566_stored#31762 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#31555_alt#31643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#31566 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#31571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31685 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#31746 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#31555 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#31579 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#31582 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#31595 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#39961 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#31566_stored#31574, ##G_T#31566_stored#31671, ##G_T#31566_stored#31701, ##G_T#31566_stored#31731, ##G_T#31566_stored#31762, ##frontier#31555_alt#31643, ##frontier#31555_in_dense#31646, #G_T#31566, #G_stored#31571, #G_stored#31655, #G_stored#31685, #G_stored#31715, #G_stored#31746, #frontier#31555, #frontier_alt#31579, #frontier_in_dense#31582, #unvisited_alt#31595, #unvisited_in_dense#31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Scalar{false, Bool}(false)
        v30 = 1
        v31 = 1
    Finch.@finch_kernel function kernel_ab9a0d24a8904b2194509ad036d84e93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v29 .= false
        for v57 = 1:v30
            for v58 = 1:v31
                v29[] |= (v0[v58,v57] > 0.0)
            end
        end
        v28 .= false
        v28[] := v29[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v28,v25,v26,v27
    end
end)

# block kernel 94
# arguments: #unvisited_in_dense#31598 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#31555_in_dense#31646 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#31642 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#31555_in_dense#31646, #unvisited_in_alt#31642, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2efa6646b159426696f81cdb0125597f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#31563 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#31563, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_1001c98b76194c9cb122857b8576f59c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v22 = 1:v9
            for v23 = 1:v10
                v0[v23,v22] := 1.0
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v1[] > 2)
        return v8,v2,v3,v4,v0,v1,v5,v6,v7
    end
end)

# block kernel 96
# arguments: #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#31563 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#31770, #W_in_dense#31773, #condition#31563, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1be98e50ac8b4a87b6a1cb2e9d34dc73(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 97
# arguments: #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#31563 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#31770, #W_in_dense#31773, #condition#31563, #upd_alt#31786, #upd_in_dense#31789, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f7bfa3face624c068a40eb76e07e7ee0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#31549 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#31550 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31551 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#31564 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#31564_local#40161 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#31550, #H_size#31551, #H_slice#31549, #W_alt#31770, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_bde62a78767b4789b773b24871495dcd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
        v14 .= 0
        v14[] := v13[]
        v14[] := (v0[] - 1)
        v1 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v2[v35,v34,identity(v14[] + 1)]
                    if !isequal(v36,false)
                        v1[v35,v34] <<Finch.initwrite(false)>>= v36
                    end
                end
            end
        end
        return v3,v4,v1,v5,v6,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

# block kernel 99
# arguments: ##H_slice#31549_stored#31778 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#31549_stored#31779 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#31770_size#31776 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#31770_size#31777 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31550 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31551 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#31549 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#31780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#31775 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#31550, #H_size#31551, #H_slice#31549, #W_alt#31770, #W_use_dense#31775, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f802556c00bd451391c5b8b1c011bf59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: #H_slice#31549 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#31550 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31551 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#31770_nnz_count#31774 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#31770_nnz_count#31774_local#40270 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#31550, #H_size#31551, #W_alt#31770, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#31770_nnz_count#31774
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8a9a3c60086d44c89b080f550705ef04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0.0
        v14 .= 0
        for v34 = 1:v15
            for v35 = 1:v16
                let v36 = v2[v35,v34]
                    let v37 = v1[v35,v34]
                        let v38 = v0[v35,v34]
                            v12[v35,v34] <<Finch.initwrite(0.0)>>= ifelse(v38,(v37 / v36),0.0)
                            v14[] += !isequal(ifelse(v38,(v37 / v36),0.0),0.0)
                        end
                    end
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v3,v4,v12,v5,v6,v7,v8,v1,v9,v10,v2,v11,v13
    end
end)

# block kernel 101
# arguments: ##W_alt#31770_stored#31781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#31770_stored#31782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#31770_size#31783 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#31770_size#31784 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31550 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31551 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#31775 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#31785 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#31550, #H_size#31551, #W_alt#31770, #W_to_sparse#31785, #W_use_dense#31775, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ced3c085bb47408f9af654f3729c04a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 102
# arguments: #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#31550 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31551 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#31775 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#31550, #H_size#31551, #W_alt#31770, #W_use_dense#31775, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_021a6591398e40e084681934b8fdda20(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        for v30 = 1:v13
            for v31 = 1:v14
                let v32 = v0[v31,v30]
                    if !isequal(v32,0.0)
                        v12[v31,v30] <<Finch.initwrite(0.0)>>= v32
                    end
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 103
# arguments: #H_slice#31549 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#31550 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31551 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#31775 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#31550, #H_size#31551, #W_alt#31770, #W_use_dense#31775, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_9ce72cbae5c9473db37572ac29d388fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(v37,(v36 / v35),0.0),0.0)
                                v13[v34,v33] <<Finch.initwrite(0.0)>>= ifelse(v37,(v36 / v35),0.0)
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v13,v1,v10,v11,v2,v12
    end
end)

# block kernel 104
# arguments: #W_use_dense#31775 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#31550 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#31551 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#31550, #H_size#31551, #W_alt#31770, #W_in_dense#31773, #W_use_dense#31775, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_95d56446dcce44bd9d2b3a8d5d8ddf54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#31552 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#31775 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#31565 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#31565_local#40514 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#31552, #W_alt#31770, #W_in_dense#31773, #W_use_dense#31775, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_e5a716639aa540c6bf975b5fd1806f36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
        v14 .= 0
        v14[] := v13[]
        v14[] := (v0[] - 2)
        v1 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v2[v35,v34,identity(v14[] + 1)]
                    if !isequal(v36,false)
                        v1[v35,v34] <<Finch.initwrite(false)>>= v36
                    end
                end
            end
        end
        return v1,v3,v4,v5,v6,v7,v2,v8,v9,v0,v10,v11,v12
    end
end)

# block kernel 106
# arguments: ##H_slice#31552_stored#31794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#31552_stored#31795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31786_size#31792 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#31786_size#31793 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#31552 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#31796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#31791 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#31552, #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_use_dense#31791, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ecaa25a7390e4a0a8dfee420e287b5f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 107
# arguments: #H_slice#31552 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#31786_nnz_count#31790 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#31786_nnz_count#31790_local#40622 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#31786_nnz_count#31790
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_8ab2d136b3db4703bbfa1fff3987d4d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v11 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        for v36 = 1:v17
                            v11[v34,v33] += ifelse(v35,(v1[v36,v34] * v2[v36,v33]),0.0)
                        end
                    end
                end
            end
        end
        v13 .= 0
        for v37 = 1:v14
            for v38 = 1:v15
                v13[] += !isequal(v11[v38,v37],0.0)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v2,v3,v11,v1,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 108
# arguments: ##upd_alt#31786_stored#31797 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31786_stored#31798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31786_size#31799 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#31786_size#31800 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#31791 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#31801 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_to_sparse#31801, #upd_use_dense#31791, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_db2cd1d64da448f59c88550dca19b510(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 109
# arguments: #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#31791 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_use_dense#31791, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_0c2d49ad18a64a91ae34da1cb29792d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= 0.0
        for v29 = 1:v12
            for v30 = 1:v13
                let v31 = v0[v30,v29]
                    if !isequal(v31,0.0)
                        v11[v30,v29] <<Finch.initwrite(0.0)>>= v31
                    end
                end
            end
        end
        return v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 110
# arguments: #H_slice#31552 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#31791 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_use_dense#31791, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_d7aea315a1fa4cb1a14ce5c6648bad58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= 0.0
        for v32 = 1:v13
            for v33 = 1:v14
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v16
                            let v36 = v2[v35,v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(ifelse(v34,(v37 * v36),0.0),0.0)
                                        v12[v33,v32] += ifelse(v34,(v37 * v36),0.0)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 111
# arguments: #upd_use_dense#31791 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_in_dense#31789, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1ab7ce19417a42939f716621580c4f9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 112
# arguments: ##H_slice#31552_stored#31805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#31552_stored#31806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31786_size#31803 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#31786_size#31804 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#31552 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#31807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#31802 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#31552, #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_use_dense#31802, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_ecaa25a7390e4a0a8dfee420e287b5f6

# block kernel 113
# arguments: #H_slice#31552 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#31786_nnz_count#31790 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#31786_nnz_count#31790_local#40915 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#31786_nnz_count#31790
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_11a7050687374b6599b190bdba3cb08a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v11 .= 0.0
        for v33 = 1:v14
            for v34 = 1:v15
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        for v36 = 1:v17
                            v11[v34,v33] += ifelse(v35,(v1[v36,v34] * v2[Finch.follow(v36),v33]),0.0)
                        end
                    end
                end
            end
        end
        v13 .= 0
        for v37 = 1:v14
            for v38 = 1:v15
                v13[] += !isequal(v11[v38,v37],0.0)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v3,v4,v11,v1,v5,v2,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 114
# arguments: ##upd_alt#31786_stored#31808 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31786_stored#31809 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#31786_size#31810 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#31786_size#31811 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#31802 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#31812 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_to_sparse#31812, #upd_use_dense#31802, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_db2cd1d64da448f59c88550dca19b510

# block kernel 115
# arguments: #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#31802 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_use_dense#31802, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_0c2d49ad18a64a91ae34da1cb29792d6

# block kernel 116
# arguments: #H_slice#31552 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#31802 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_use_dense#31802, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_bce629cdcaed4bf393a82f25d1f528ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= 0.0
        for v32 = 1:v13
            for v33 = 1:v14
                let v34 = v0[v33,v32]
                    if !isequal(v34,false)
                        for v35 = 1:v16
                            let v36 = v2[Finch.follow(v35),v32]
                                let v37 = v1[v35,v33]
                                    if !isequal(ifelse(v34,(v37 * v36),0.0),0.0)
                                        v12[v33,v32] += ifelse(v34,(v37 * v36),0.0)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v1,v7,v2,v8,v9,v10,v11,v12
    end
end)

# block kernel 117
# arguments: #upd_use_dense#31802 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_in_dense#31789, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_1ab7ce19417a42939f716621580c4f9d

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#31789 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_in_dense#31789, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_9bf9bf524bfd49ddaf5a5afe3fd12d40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31789 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#31770, #W_in_dense#31773, #upd_alt#31786, #upd_in_dense#31789, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_78ac94c285af4edb99c5a2ab21a0e51e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#31770 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#31773 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#31786 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#31789 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#31560 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#31563 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#31770, #W_in_dense#31773, #condition#31563, #upd_alt#31786, #upd_in_dense#31789, G, H, W, bc_update, d, nS0, paths, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6bd5a287a9fa451db18c1f71928956ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#31558 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#41249 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_77795358fc404b86a4e28bb1c566a8c6(v0,v1,v2,v3,v4,v5,v6)
        v4 .= 0
        v4[] := v1[]
        v2 .= 0.0
        for v9 = 1:v5
            for v10 = 1:v6
                v2[v10] += v0[v10,v9]
            end
        end
        for v11 = 1:v6
            v3[v11] := (v2[v11] - v4[])
        end
        return v3
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))
glam_alloc_6(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1, 1)))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))

function betweenness(G, S)
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_31599, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_31599_local_31862, _init_arg_31556, _init_arg_31557, _frontier_31555, _G_T_31566, _G_stored_31571, __G_T_31566_stored_31574, _init_arg_31580, _init_arg_31581, _frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, _frontier_in_dense_31582, _init_arg_31596, _init_arg_31597, _unvisited_alt_31595, _unvisited_in_dense_31598, _init_arg_31644, _init_arg_31645, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, __frontier_31555_in_dense_31646, _G_stored_31655, __G_T_31566_stored_31671, _G_stored_31685, __G_T_31566_stored_31701, _G_stored_31715, __G_T_31566_stored_31731, _G_stored_31746, __G_T_31566_stored_31762, _init_arg_31562, __init_arg_31562_local_32220, _unvisited_size_31601, _unvisited_size_31602, _unvisited_stored_31603, _unvisited_stored_31604, _unvisited_est_31605, _unvisited_use_dense_31600, _unvisited_nnz_delta_32481, __unvisited_nnz_delta_32481_local_32567, _unvisited_stored_31606, _unvisited_stored_31607, _unvisited_size_31608, _unvisited_size_31609, _unvisited_to_sparse_31610, _unvisited_size_31611, _unvisited_size_31612, __unvisited_alt_31595_stored_31613, __unvisited_alt_31595_stored_31614, _unvisited_est_31615, __unvisited_nnz_count_31599_local_32991, _unvisited_stored_31616, _unvisited_stored_31617, _unvisited_size_31618, _unvisited_size_31619, _unvisited_to_sparse_31620, _frontier_stored_31567, _unvisited_stored_31568, _frontier_stored_31569, _G_size_31570, _unvisited_stored_31572, __G_T_31566_size_31573, _frontier_size_31575, _push_pull_cost_31576, _push_pull_cost_31577, _push_pull_condition_31578, ___frontier_31555_alt_31643_size_31649, ___frontier_31555_alt_31643_size_31650, __frontier_alt_31579_size_31651, _unvisited_stored_31652, __frontier_alt_31579_size_31653, _G_size_31654, _unvisited_stored_31656, __frontier_31555_est_31657, __frontier_31555_use_dense_31648, ____frontier_31555_alt_31643_nnz_count_31647_local_33527, ___frontier_31555_alt_31643_stored_31658, ___frontier_31555_alt_31643_stored_31659, ___frontier_31555_alt_31643_size_31660, ___frontier_31555_alt_31643_size_31661, __frontier_31555_to_sparse_31662, ___frontier_31555_alt_31643_size_31664, ___frontier_31555_alt_31643_size_31665, __frontier_alt_31579_size_31666, _unvisited_stored_31667, __G_T_31566_size_31668, _unvisited_stored_31669, __frontier_alt_31579_size_31670, __frontier_31555_est_31672, __frontier_31555_use_dense_31663, _short_circuit_33968, ____frontier_31555_alt_31643_nnz_count_31647_local_34055, ___frontier_31555_alt_31643_stored_31673, ___frontier_31555_alt_31643_stored_31674, ___frontier_31555_alt_31643_size_31675, ___frontier_31555_alt_31643_size_31676, __frontier_31555_to_sparse_31677, _short_circuit_34058, ___frontier_31555_alt_31643_size_31679, ___frontier_31555_alt_31643_size_31680, __frontier_alt_31579_size_31681, __unvisited_alt_31595_size_31682, __frontier_alt_31579_size_31683, _G_size_31684, __unvisited_alt_31595_stored_31686, __frontier_31555_est_31687, __frontier_31555_use_dense_31678, ____frontier_31555_alt_31643_nnz_count_31647_local_34684, ___frontier_31555_alt_31643_stored_31688, ___frontier_31555_alt_31643_stored_31689, ___frontier_31555_alt_31643_size_31690, ___frontier_31555_alt_31643_size_31691, __frontier_31555_to_sparse_31692, ___frontier_31555_alt_31643_size_31694, ___frontier_31555_alt_31643_size_31695, __frontier_alt_31579_size_31696, __unvisited_alt_31595_size_31697, __G_T_31566_size_31698, __unvisited_alt_31595_stored_31699, __frontier_alt_31579_size_31700, __frontier_31555_est_31702, __frontier_31555_use_dense_31693, _short_circuit_35125, ____frontier_31555_alt_31643_nnz_count_31647_local_35212, ___frontier_31555_alt_31643_stored_31703, ___frontier_31555_alt_31643_stored_31704, ___frontier_31555_alt_31643_size_31705, ___frontier_31555_alt_31643_size_31706, __frontier_31555_to_sparse_31707, _short_circuit_35215, __init_arg_31562_local_32308, _unvisited_size_31622, _unvisited_size_31623, _unvisited_stored_31624, _unvisited_stored_31625, _unvisited_est_31626, _unvisited_use_dense_31621, _unvisited_nnz_delta_35729, __unvisited_nnz_delta_35729_local_35815, _unvisited_stored_31627, _unvisited_stored_31628, _unvisited_size_31629, _unvisited_size_31630, _unvisited_to_sparse_31631, _unvisited_size_31632, _unvisited_size_31633, __unvisited_alt_31595_stored_31634, __unvisited_alt_31595_stored_31635, _unvisited_est_31636, __unvisited_nnz_count_31599_local_36239, _unvisited_stored_31637, _unvisited_stored_31638, _unvisited_size_31639, _unvisited_size_31640, _unvisited_to_sparse_31641, ___frontier_31555_alt_31643_size_31709, ___frontier_31555_alt_31643_size_31710, _frontier_stored_31711, _unvisited_stored_31712, _frontier_stored_31713, _G_size_31714, _unvisited_stored_31716, __frontier_31555_est_31717, __frontier_31555_use_dense_31708, ____frontier_31555_alt_31643_nnz_count_31647_local_36775, ___frontier_31555_alt_31643_stored_31718, ___frontier_31555_alt_31643_stored_31719, ___frontier_31555_alt_31643_size_31720, ___frontier_31555_alt_31643_size_31721, __frontier_31555_to_sparse_31722, ___frontier_31555_alt_31643_size_31724, ___frontier_31555_alt_31643_size_31725, _frontier_stored_31726, _unvisited_stored_31727, __G_T_31566_size_31728, _unvisited_stored_31729, _frontier_stored_31730, _frontier_size_31732, __frontier_31555_est_31733, __frontier_31555_use_dense_31723, _short_circuit_37218, ____frontier_31555_alt_31643_nnz_count_31647_local_37305, ___frontier_31555_alt_31643_stored_31734, ___frontier_31555_alt_31643_stored_31735, ___frontier_31555_alt_31643_size_31736, ___frontier_31555_alt_31643_size_31737, __frontier_31555_to_sparse_31738, _short_circuit_37308, ___frontier_31555_alt_31643_size_31740, ___frontier_31555_alt_31643_size_31741, _frontier_stored_31742, __unvisited_alt_31595_size_31743, _frontier_stored_31744, _G_size_31745, __unvisited_alt_31595_stored_31747, __frontier_31555_est_31748, __frontier_31555_use_dense_31739, ____frontier_31555_alt_31643_nnz_count_31647_local_37934, ___frontier_31555_alt_31643_stored_31749, ___frontier_31555_alt_31643_stored_31750, ___frontier_31555_alt_31643_size_31751, ___frontier_31555_alt_31643_size_31752, __frontier_31555_to_sparse_31753, ___frontier_31555_alt_31643_size_31755, ___frontier_31555_alt_31643_size_31756, _frontier_stored_31757, __unvisited_alt_31595_size_31758, __G_T_31566_size_31759, __unvisited_alt_31595_stored_31760, _frontier_stored_31761, _frontier_size_31763, __frontier_31555_est_31764, __frontier_31555_use_dense_31754, _short_circuit_38377, ____frontier_31555_alt_31643_nnz_count_31647_local_38464, ___frontier_31555_alt_31643_stored_31765, ___frontier_31555_alt_31643_stored_31766, ___frontier_31555_alt_31643_size_31767, ___frontier_31555_alt_31643_size_31768, __frontier_31555_to_sparse_31769, _short_circuit_38467, __frontier_alt_31579_size_31585, __frontier_alt_31579_size_31586, __frontier_31555_stored_31587, __frontier_31555_stored_31588, _frontier_est_31589, _frontier_use_dense_31584, ___frontier_alt_31579_nnz_count_31583_local_39074, __frontier_alt_31579_stored_31590, __frontier_alt_31579_stored_31591, __frontier_alt_31579_size_31592, __frontier_alt_31579_size_31593, _frontier_to_sparse_31594, ___frontier_alt_31579_nnz_count_31583_local_39518, _nonempty_local_39871, _nonempty_local_39961, _unvisited_in_alt_31642, _condition_31563, _init_arg_31771, _init_arg_31772, _W_alt_31770, __W_alt_31770_nnz_count_31774, _W_in_dense_31773, _init_arg_31787, _init_arg_31788, _upd_alt_31786, __upd_alt_31786_nnz_count_31790, _upd_in_dense_31789, _H_size_31550, _H_size_31551, _H_slice_31549, _init_arg_31564, __init_arg_31564_local_40161, __W_alt_31770_size_31776, __W_alt_31770_size_31777, __H_slice_31549_stored_31778, __H_slice_31549_stored_31779, _W_est_31780, _W_use_dense_31775, ___W_alt_31770_nnz_count_31774_local_40270, __W_alt_31770_stored_31781, __W_alt_31770_stored_31782, __W_alt_31770_size_31783, __W_alt_31770_size_31784, _W_to_sparse_31785, _H_slice_31552, _init_arg_31565, __init_arg_31565_local_40514, __upd_alt_31786_size_31792, __upd_alt_31786_size_31793, __H_slice_31552_stored_31794, __H_slice_31552_stored_31795, _upd_est_31796, _upd_use_dense_31791, ___upd_alt_31786_nnz_count_31790_local_40622, __upd_alt_31786_stored_31797, __upd_alt_31786_stored_31798, __upd_alt_31786_size_31799, __upd_alt_31786_size_31800, _upd_to_sparse_31801, __upd_alt_31786_size_31803, __upd_alt_31786_size_31804, __H_slice_31552_stored_31805, __H_slice_31552_stored_31806, _upd_est_31807, _upd_use_dense_31802, ___upd_alt_31786_nnz_count_31790_local_40915, __upd_alt_31786_stored_31808, __upd_alt_31786_stored_31809, __upd_alt_31786_size_31810, __upd_alt_31786_size_31811, _upd_to_sparse_31812, _d_31560, centrality, _centrality_31558, _nS0_local_41249
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_31599 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_31599 = glam_release!(_unvisited_nnz_count_31599, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_31599 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_31599_local_31862 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_31599, ) = kernel_a27ceba2b6b941fd94ba247bce13547f(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_31599, __unvisited_nnz_count_31599_local_31862, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_31599_local_31862 = glam_release!(__unvisited_nnz_count_31599_local_31862, glam_args)
    _init_arg_31556 = glam_size(frontier, 0)
    _init_arg_31557 = glam_size(frontier, 1)
    _frontier_31555 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_31556[]) * Int(_init_arg_31557[]))), Int(_init_arg_31557[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_31556[]) + 1)), zeros(Bool, Int(_init_arg_31556[]) * Int(_init_arg_31557[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_31556[])))
    _init_arg_31556 = glam_release!(_init_arg_31556, glam_args)
    _init_arg_31557 = glam_release!(_init_arg_31557, glam_args)
    _G_T_31566 = glam_transpose(G, (1, 0,))
    _G_stored_31571 = glam_dimension_size(G, 1)
    __G_T_31566_stored_31574 = glam_dimension_size(_G_T_31566, 1)
    _init_arg_31580 = glam_size(frontier, 0)
    _init_arg_31581 = glam_size(frontier, 1)
    _frontier_alt_31579 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_31580[]) * Int(_init_arg_31581[]))), Int(_init_arg_31581[])), Int(_init_arg_31580[])))
    _init_arg_31580 = glam_release!(_init_arg_31580, glam_args)
    _init_arg_31581 = glam_release!(_init_arg_31581, glam_args)
    __frontier_alt_31579_nnz_count_31583 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_31582 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_31566_stored_31574, _G_T_31566, _G_stored_31571, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_a463b9acfe8e45cd94865d9f18081d24(__G_T_31566_stored_31574, _G_T_31566, _G_stored_31571, _frontier_31555, _frontier_alt_31579, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_31582)
    _init_arg_31596 = glam_size(unvisited, 0)
    _init_arg_31597 = glam_size(unvisited, 1)
    _unvisited_alt_31595 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_31596[]) * Int(_init_arg_31597[]))), Int(_init_arg_31597[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_31596[]) + 1)), zeros(Bool, Int(_init_arg_31596[]) * Int(_init_arg_31597[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_31596[])))
    _init_arg_31596 = glam_release!(_init_arg_31596, glam_args)
    _init_arg_31597 = glam_release!(_init_arg_31597, glam_args)
    _unvisited_in_dense_31598 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_31566_stored_31574, _G_T_31566, _G_stored_31571, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_7c10b84f3e254632b3b269a0d7dd62e7(__G_T_31566_stored_31574, _G_T_31566, _G_stored_31571, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_31598)
    _init_arg_31644 = glam_size(_frontier_31555, 0)
    _init_arg_31645 = glam_size(_frontier_31555, 1)
    __frontier_31555_alt_31643 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_31644[]) * Int(_init_arg_31645[]))), Int(_init_arg_31645[])), Int(_init_arg_31644[])))
    _init_arg_31644 = glam_release!(_init_arg_31644, glam_args)
    _init_arg_31645 = glam_release!(_init_arg_31645, glam_args)
    ___frontier_31555_alt_31643_nnz_count_31647 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_31566_stored_31574, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_51482f8354e34ac8ad2c68deed04d75a(__G_T_31566_stored_31574, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_31555_in_dense_31646)
    _G_stored_31655 = glam_dimension_size(G, 1)
    __G_T_31566_stored_31671 = glam_dimension_size(_G_T_31566, 1)
    _G_stored_31685 = glam_dimension_size(G, 1)
    __G_T_31566_stored_31701 = glam_dimension_size(_G_T_31566, 1)
    _G_stored_31715 = glam_dimension_size(G, 1)
    __G_T_31566_stored_31731 = glam_dimension_size(_G_T_31566, 1)
    _G_stored_31746 = glam_dimension_size(G, 1)
    __G_T_31566_stored_31762 = glam_dimension_size(_G_T_31566, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c7f1b3a958754f969ce06e0122805400(d, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_31555_in_dense_31646 = glam_release!(__frontier_31555_in_dense_31646, glam_args)
        if _frontier_in_dense_31582[]
            _frontier_in_dense_31582 = glam_release!(_frontier_in_dense_31582, glam_args)
            _init_arg_31562 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_31562_local_32220 = Finch.Scalar{0, Int64}(0)
            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_595443d14297483fb31c9945705e59c9(paths, _frontier_alt_31579, d, H, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_alt_31595, _unvisited_in_dense_31598, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_31562, __init_arg_31562_local_32220, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_31562_local_32220 = glam_release!(__init_arg_31562_local_32220, glam_args)
            _init_arg_31562 = glam_release!(_init_arg_31562, glam_args)
            if _unvisited_in_dense_31598[]
                _unvisited_in_dense_31598 = glam_release!(_unvisited_in_dense_31598, glam_args)
                _unvisited_size_31601 = glam_size(unvisited, 0)
                _unvisited_size_31602 = glam_size(unvisited, 1)
                _unvisited_stored_31603 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                _unvisited_stored_31604 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                _unvisited_est_31605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_31600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4516627119e546a785f2703d8745e3c6(_unvisited_stored_31603, _unvisited_stored_31604, _unvisited_size_31601, _unvisited_size_31602, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_31605, _unvisited_use_dense_31600)
                _unvisited_est_31605 = glam_release!(_unvisited_est_31605, glam_args)
                _unvisited_size_31601 = glam_release!(_unvisited_size_31601, glam_args)
                _unvisited_size_31602 = glam_release!(_unvisited_size_31602, glam_args)
                _unvisited_stored_31603 = glam_release!(_unvisited_stored_31603, glam_args)
                _unvisited_stored_31604 = glam_release!(_unvisited_stored_31604, glam_args)
                if _unvisited_use_dense_31600[]
                    _unvisited_nnz_delta_32481 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_32481_local_32567 = Finch.Scalar{0, Int64}(0)
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_31599, ) = kernel_912ac5f213aa4288b1c5dbe253c15ef6(unvisited, _frontier_alt_31579, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_31599, _unvisited_nnz_delta_32481, __unvisited_nnz_delta_32481_local_32567, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_32481_local_32567 = glam_release!(__unvisited_nnz_delta_32481_local_32567, glam_args)
                    _unvisited_nnz_delta_32481 = glam_release!(_unvisited_nnz_delta_32481, glam_args)
                    _unvisited_use_dense_31600 = glam_release!(_unvisited_use_dense_31600, glam_args)
                    _unvisited_stored_31606 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                    _unvisited_stored_31607 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                    _unvisited_size_31608 = glam_size(unvisited, 0)
                    _unvisited_size_31609 = glam_size(unvisited, 1)
                    _unvisited_use_dense_31600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_31610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_to_sparse_31610, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3573ac0469634fb7b685da660750508a(_unvisited_stored_31606, _unvisited_stored_31607, _unvisited_size_31608, _unvisited_size_31609, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_31600, _unvisited_to_sparse_31610)
                    _unvisited_size_31608 = glam_release!(_unvisited_size_31608, glam_args)
                    _unvisited_size_31609 = glam_release!(_unvisited_size_31609, glam_args)
                    _unvisited_stored_31606 = glam_release!(_unvisited_stored_31606, glam_args)
                    _unvisited_stored_31607 = glam_release!(_unvisited_stored_31607, glam_args)
                    if _unvisited_to_sparse_31610[]
                        _unvisited_to_sparse_31610 = glam_release!(_unvisited_to_sparse_31610, glam_args)
                        _unvisited_alt_31595 = glam_release!(_unvisited_alt_31595, glam_args)
                        _unvisited_alt_31595 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_248071204d074d6fb3e67420a7d7df3f(unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_31595, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_31610 = glam_release!(_unvisited_to_sparse_31610, glam_args)
                    end
                else
                    _unvisited_alt_31595 = glam_release!(_unvisited_alt_31595, glam_args)
                    _unvisited_alt_31595 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_02708726c3c447918a6521e5868eda22(unvisited, _frontier_alt_31579, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_31595, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_31598 = glam_release!(_unvisited_in_dense_31598, glam_args)
                _unvisited_size_31611 = glam_size(unvisited, 0)
                _unvisited_size_31612 = glam_size(unvisited, 1)
                __unvisited_alt_31595_stored_31613 = glam_dimension_size(_unvisited_alt_31595, 0)
                __unvisited_alt_31595_stored_31614 = glam_dimension_size(_unvisited_alt_31595, 1)
                _unvisited_est_31615 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_31600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4516627119e546a785f2703d8745e3c6(__unvisited_alt_31595_stored_31613, __unvisited_alt_31595_stored_31614, _unvisited_size_31611, _unvisited_size_31612, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_31615, _unvisited_use_dense_31600)
                __unvisited_alt_31595_stored_31613 = glam_release!(__unvisited_alt_31595_stored_31613, glam_args)
                __unvisited_alt_31595_stored_31614 = glam_release!(__unvisited_alt_31595_stored_31614, glam_args)
                _unvisited_est_31615 = glam_release!(_unvisited_est_31615, glam_args)
                _unvisited_size_31611 = glam_release!(_unvisited_size_31611, glam_args)
                _unvisited_size_31612 = glam_release!(_unvisited_size_31612, glam_args)
                if _unvisited_use_dense_31600[]
                    _unvisited_nnz_count_31599 = glam_release!(_unvisited_nnz_count_31599, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_31595, 0), finch_size(_unvisited_alt_31595, 1), ))
                    _unvisited_nnz_count_31599 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_31599_local_32991 = Finch.Scalar{0, Int64}(0)
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_31599, ) = kernel_449222de73b944779a0977e18849cd55(_unvisited_alt_31595, _frontier_alt_31579, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_31599, __unvisited_nnz_count_31599_local_32991, finch_size(_unvisited_alt_31595, 0), finch_size(_unvisited_alt_31595, 1))
                    __unvisited_nnz_count_31599_local_32991 = glam_release!(__unvisited_nnz_count_31599_local_32991, glam_args)
                    _unvisited_use_dense_31600 = glam_release!(_unvisited_use_dense_31600, glam_args)
                    _unvisited_stored_31616 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                    _unvisited_stored_31617 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                    _unvisited_size_31618 = glam_size(unvisited, 0)
                    _unvisited_size_31619 = glam_size(unvisited, 1)
                    _unvisited_use_dense_31600 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_31620 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_to_sparse_31620, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3573ac0469634fb7b685da660750508a(_unvisited_stored_31616, _unvisited_stored_31617, _unvisited_size_31618, _unvisited_size_31619, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_31600, _unvisited_to_sparse_31620)
                    _unvisited_size_31618 = glam_release!(_unvisited_size_31618, glam_args)
                    _unvisited_size_31619 = glam_release!(_unvisited_size_31619, glam_args)
                    _unvisited_stored_31616 = glam_release!(_unvisited_stored_31616, glam_args)
                    _unvisited_stored_31617 = glam_release!(_unvisited_stored_31617, glam_args)
                    if _unvisited_to_sparse_31620[]
                        _unvisited_to_sparse_31620 = glam_release!(_unvisited_to_sparse_31620, glam_args)
                        _unvisited_alt_31595 = glam_release!(_unvisited_alt_31595, glam_args)
                        _unvisited_alt_31595 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_248071204d074d6fb3e67420a7d7df3f(unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_31595, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_31620 = glam_release!(_unvisited_to_sparse_31620, glam_args)
                    end
                else
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_532796af722341e2b4fb24c0e30d86a0(_unvisited_alt_31595, _frontier_alt_31579, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_31595, 0), finch_size(_unvisited_alt_31595, 1))
                end
            end
            _unvisited_in_dense_31598 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, _unvisited_use_dense_31600, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f82f463eebcc46de97f1c29212a7b4d0(_unvisited_use_dense_31600, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_31598)
            _frontier_stored_31567 = glam_nnz(_frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, 0)
            if _unvisited_use_dense_31600[]
                _unvisited_use_dense_31600 = glam_release!(_unvisited_use_dense_31600, glam_args)
                _unvisited_stored_31568 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                _frontier_stored_31569 = glam_nnz(_frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, 1)
                _G_size_31570 = glam_size(G, 0)
                _unvisited_stored_31572 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                __G_T_31566_size_31573 = glam_size(_G_T_31566, 0)
                _frontier_size_31575 = glam_size(_frontier_alt_31579, 1)
                _push_pull_cost_31576 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_31577 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_31578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _push_pull_condition_31578, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4030df8e4ef94af3bf03008d47e5ed58(_frontier_stored_31567, _unvisited_stored_31568, _frontier_stored_31569, _G_size_31570, _G_stored_31571, _unvisited_stored_31572, __G_T_31566_size_31573, __G_T_31566_stored_31574, _frontier_size_31575, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_31576, _push_pull_cost_31577, _push_pull_condition_31578)
                __G_T_31566_size_31573 = glam_release!(__G_T_31566_size_31573, glam_args)
                _G_size_31570 = glam_release!(_G_size_31570, glam_args)
                _frontier_size_31575 = glam_release!(_frontier_size_31575, glam_args)
                _frontier_stored_31567 = glam_release!(_frontier_stored_31567, glam_args)
                _frontier_stored_31569 = glam_release!(_frontier_stored_31569, glam_args)
                _push_pull_cost_31576 = glam_release!(_push_pull_cost_31576, glam_args)
                _push_pull_cost_31577 = glam_release!(_push_pull_cost_31577, glam_args)
                _unvisited_stored_31568 = glam_release!(_unvisited_stored_31568, glam_args)
                _unvisited_stored_31572 = glam_release!(_unvisited_stored_31572, glam_args)
                if _push_pull_condition_31578[]
                    _push_pull_condition_31578 = glam_release!(_push_pull_condition_31578, glam_args)
                    ___frontier_31555_alt_31643_size_31649 = glam_size(__frontier_31555_alt_31643, 0)
                    ___frontier_31555_alt_31643_size_31650 = glam_size(__frontier_31555_alt_31643, 1)
                    __frontier_alt_31579_size_31651 = glam_size(_frontier_alt_31579, 0)
                    _unvisited_stored_31652 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                    __frontier_alt_31579_size_31653 = glam_size(_frontier_alt_31579, 1)
                    _G_size_31654 = glam_size(G, 0)
                    _unvisited_stored_31656 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                    __frontier_31555_est_31657 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_31555_use_dense_31648 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31648, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f7986dd519fb4ba8ab4dcf91fffcfa76(__frontier_alt_31579_size_31651, _unvisited_stored_31652, __frontier_alt_31579_size_31653, _G_size_31654, _G_stored_31655, _unvisited_stored_31656, ___frontier_31555_alt_31643_size_31649, ___frontier_31555_alt_31643_size_31650, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_est_31657, __frontier_31555_use_dense_31648)
                    ___frontier_31555_alt_31643_size_31649 = glam_release!(___frontier_31555_alt_31643_size_31649, glam_args)
                    ___frontier_31555_alt_31643_size_31650 = glam_release!(___frontier_31555_alt_31643_size_31650, glam_args)
                    __frontier_31555_est_31657 = glam_release!(__frontier_31555_est_31657, glam_args)
                    __frontier_alt_31579_size_31651 = glam_release!(__frontier_alt_31579_size_31651, glam_args)
                    __frontier_alt_31579_size_31653 = glam_release!(__frontier_alt_31579_size_31653, glam_args)
                    _G_size_31654 = glam_release!(_G_size_31654, glam_args)
                    _unvisited_stored_31652 = glam_release!(_unvisited_stored_31652, glam_args)
                    _unvisited_stored_31656 = glam_release!(_unvisited_stored_31656, glam_args)
                    if __frontier_31555_use_dense_31648[]
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
                        __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
                        __frontier_31555_alt_31643 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_31579, 0), finch_size(G, 1), ))
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_31555_alt_31643_nnz_count_31647_local_33527 = Finch.Scalar{0, Int64}(0)
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_31555_alt_31643_nnz_count_31647, ) = kernel_602f9b6be0844050b814d396966ba0c7(_frontier_alt_31579, G, unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_alt_31595, _unvisited_in_dense_31598, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, ____frontier_31555_alt_31643_nnz_count_31647_local_33527, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), finch_size(G, 1))
                        ____frontier_31555_alt_31643_nnz_count_31647_local_33527 = glam_release!(____frontier_31555_alt_31643_nnz_count_31647_local_33527, glam_args)
                        __frontier_31555_use_dense_31648 = glam_release!(__frontier_31555_use_dense_31648, glam_args)
                        ___frontier_31555_alt_31643_stored_31658 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
                        ___frontier_31555_alt_31643_stored_31659 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
                        ___frontier_31555_alt_31643_size_31660 = glam_size(__frontier_31555_alt_31643, 0)
                        ___frontier_31555_alt_31643_size_31661 = glam_size(__frontier_31555_alt_31643, 1)
                        __frontier_31555_use_dense_31648 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_31555_to_sparse_31662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_to_sparse_31662, __frontier_31555_use_dense_31648, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d785495acb0548e8a1ed75ae15c4bd0d(___frontier_31555_alt_31643_stored_31658, ___frontier_31555_alt_31643_stored_31659, ___frontier_31555_alt_31643_size_31660, ___frontier_31555_alt_31643_size_31661, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_use_dense_31648, __frontier_31555_to_sparse_31662)
                        ___frontier_31555_alt_31643_size_31660 = glam_release!(___frontier_31555_alt_31643_size_31660, glam_args)
                        ___frontier_31555_alt_31643_size_31661 = glam_release!(___frontier_31555_alt_31643_size_31661, glam_args)
                        ___frontier_31555_alt_31643_stored_31658 = glam_release!(___frontier_31555_alt_31643_stored_31658, glam_args)
                        ___frontier_31555_alt_31643_stored_31659 = glam_release!(___frontier_31555_alt_31643_stored_31659, glam_args)
                        if __frontier_31555_to_sparse_31662[]
                            __frontier_31555_to_sparse_31662 = glam_release!(__frontier_31555_to_sparse_31662, glam_args)
                            _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                            _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31648, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fcf8ddd8be6444a5b5c13480cd15273e(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_use_dense_31648, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                        else
                            __frontier_31555_to_sparse_31662 = glam_release!(__frontier_31555_to_sparse_31662, glam_args)
                        end
                    else
                        _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                        _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_31579, 0), finch_size(G, 1), ))
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31648, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bb44907723894c7fb9a2643fa902dd79(_frontier_alt_31579, G, unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31648, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _unvisited_alt_31595, _unvisited_in_dense_31598, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_31555, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), finch_size(G, 1))
                    end
                    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b587529a5e524ca5aacb0e9857d85e2e(__frontier_31555_use_dense_31648, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_in_dense_31646)
                    __frontier_31555_use_dense_31648 = glam_release!(__frontier_31555_use_dense_31648, glam_args)
                else
                    _push_pull_condition_31578 = glam_release!(_push_pull_condition_31578, glam_args)
                    ___frontier_31555_alt_31643_size_31664 = glam_size(__frontier_31555_alt_31643, 0)
                    ___frontier_31555_alt_31643_size_31665 = glam_size(__frontier_31555_alt_31643, 1)
                    __frontier_alt_31579_size_31666 = glam_size(_frontier_alt_31579, 0)
                    _unvisited_stored_31667 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                    __G_T_31566_size_31668 = glam_size(_G_T_31566, 0)
                    _unvisited_stored_31669 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                    __frontier_alt_31579_size_31670 = glam_size(_frontier_alt_31579, 1)
                    __frontier_31555_est_31672 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_31555_use_dense_31663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31663, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a482f8ff661945e4a175ca1bd03fa821(__frontier_alt_31579_size_31666, _unvisited_stored_31667, __G_T_31566_size_31668, _unvisited_stored_31669, __frontier_alt_31579_size_31670, __G_T_31566_stored_31671, ___frontier_31555_alt_31643_size_31664, ___frontier_31555_alt_31643_size_31665, __G_T_31566_stored_31574, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_est_31672, __frontier_31555_use_dense_31663)
                    ___frontier_31555_alt_31643_size_31664 = glam_release!(___frontier_31555_alt_31643_size_31664, glam_args)
                    ___frontier_31555_alt_31643_size_31665 = glam_release!(___frontier_31555_alt_31643_size_31665, glam_args)
                    __G_T_31566_size_31668 = glam_release!(__G_T_31566_size_31668, glam_args)
                    __frontier_31555_est_31672 = glam_release!(__frontier_31555_est_31672, glam_args)
                    __frontier_alt_31579_size_31666 = glam_release!(__frontier_alt_31579_size_31666, glam_args)
                    __frontier_alt_31579_size_31670 = glam_release!(__frontier_alt_31579_size_31670, glam_args)
                    _unvisited_stored_31667 = glam_release!(_unvisited_stored_31667, glam_args)
                    _unvisited_stored_31669 = glam_release!(_unvisited_stored_31669, glam_args)
                    if __frontier_31555_use_dense_31663[]
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
                        __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
                        __frontier_31555_alt_31643 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_31579, 0), finch_size(_G_T_31566, 0), ))
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_33968 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_31555_alt_31643_nnz_count_31647_local_34055 = Finch.Scalar{0, Int64}(0)
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_31555_alt_31643_nnz_count_31647, ) = kernel_db532c41ee4544a5ba6cbe23e37ddb1b(_frontier_alt_31579, _G_T_31566, unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, _short_circuit_33968, ____frontier_31555_alt_31643_nnz_count_31647_local_34055, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), finch_size(_G_T_31566, 0))
                        ____frontier_31555_alt_31643_nnz_count_31647_local_34055 = glam_release!(____frontier_31555_alt_31643_nnz_count_31647_local_34055, glam_args)
                        __frontier_31555_use_dense_31663 = glam_release!(__frontier_31555_use_dense_31663, glam_args)
                        _short_circuit_33968 = glam_release!(_short_circuit_33968, glam_args)
                        ___frontier_31555_alt_31643_stored_31673 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
                        ___frontier_31555_alt_31643_stored_31674 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
                        ___frontier_31555_alt_31643_size_31675 = glam_size(__frontier_31555_alt_31643, 0)
                        ___frontier_31555_alt_31643_size_31676 = glam_size(__frontier_31555_alt_31643, 1)
                        __frontier_31555_use_dense_31663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_31555_to_sparse_31677 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_to_sparse_31677, __frontier_31555_use_dense_31663, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d785495acb0548e8a1ed75ae15c4bd0d(___frontier_31555_alt_31643_stored_31673, ___frontier_31555_alt_31643_stored_31674, ___frontier_31555_alt_31643_size_31675, ___frontier_31555_alt_31643_size_31676, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_use_dense_31663, __frontier_31555_to_sparse_31677)
                        ___frontier_31555_alt_31643_size_31675 = glam_release!(___frontier_31555_alt_31643_size_31675, glam_args)
                        ___frontier_31555_alt_31643_size_31676 = glam_release!(___frontier_31555_alt_31643_size_31676, glam_args)
                        ___frontier_31555_alt_31643_stored_31673 = glam_release!(___frontier_31555_alt_31643_stored_31673, glam_args)
                        ___frontier_31555_alt_31643_stored_31674 = glam_release!(___frontier_31555_alt_31643_stored_31674, glam_args)
                        if __frontier_31555_to_sparse_31677[]
                            __frontier_31555_to_sparse_31677 = glam_release!(__frontier_31555_to_sparse_31677, glam_args)
                            _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                            _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31663, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fcf8ddd8be6444a5b5c13480cd15273e(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_use_dense_31663, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                        else
                            __frontier_31555_to_sparse_31677 = glam_release!(__frontier_31555_to_sparse_31677, glam_args)
                        end
                    else
                        _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                        _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_31579, 0), finch_size(_G_T_31566, 0), ))
                        _short_circuit_34058 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31663, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1e83ee63e13040d98b03fc1c892b9027(_frontier_alt_31579, _G_T_31566, unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31663, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_31555, _short_circuit_34058, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), finch_size(_G_T_31566, 0))
                        _short_circuit_34058 = glam_release!(_short_circuit_34058, glam_args)
                    end
                    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b587529a5e524ca5aacb0e9857d85e2e(__frontier_31555_use_dense_31663, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_in_dense_31646)
                    __frontier_31555_use_dense_31663 = glam_release!(__frontier_31555_use_dense_31663, glam_args)
                end
            else
                _unvisited_use_dense_31600 = glam_release!(_unvisited_use_dense_31600, glam_args)
                _unvisited_stored_31568 = glam_dimension_size(_unvisited_alt_31595, 0)
                _frontier_stored_31569 = glam_nnz(_frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, 1)
                _G_size_31570 = glam_size(G, 0)
                _unvisited_stored_31572 = glam_dimension_size(_unvisited_alt_31595, 1)
                __G_T_31566_size_31573 = glam_size(_G_T_31566, 0)
                _frontier_size_31575 = glam_size(_frontier_alt_31579, 1)
                _push_pull_cost_31576 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_31577 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_31578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _push_pull_condition_31578, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4030df8e4ef94af3bf03008d47e5ed58(_frontier_stored_31567, _unvisited_stored_31568, _frontier_stored_31569, _G_size_31570, _G_stored_31571, _unvisited_stored_31572, __G_T_31566_size_31573, __G_T_31566_stored_31574, _frontier_size_31575, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_31576, _push_pull_cost_31577, _push_pull_condition_31578)
                __G_T_31566_size_31573 = glam_release!(__G_T_31566_size_31573, glam_args)
                _G_size_31570 = glam_release!(_G_size_31570, glam_args)
                _frontier_size_31575 = glam_release!(_frontier_size_31575, glam_args)
                _frontier_stored_31567 = glam_release!(_frontier_stored_31567, glam_args)
                _frontier_stored_31569 = glam_release!(_frontier_stored_31569, glam_args)
                _push_pull_cost_31576 = glam_release!(_push_pull_cost_31576, glam_args)
                _push_pull_cost_31577 = glam_release!(_push_pull_cost_31577, glam_args)
                _unvisited_stored_31568 = glam_release!(_unvisited_stored_31568, glam_args)
                _unvisited_stored_31572 = glam_release!(_unvisited_stored_31572, glam_args)
                if _push_pull_condition_31578[]
                    _push_pull_condition_31578 = glam_release!(_push_pull_condition_31578, glam_args)
                    ___frontier_31555_alt_31643_size_31679 = glam_size(__frontier_31555_alt_31643, 0)
                    ___frontier_31555_alt_31643_size_31680 = glam_size(__frontier_31555_alt_31643, 1)
                    __frontier_alt_31579_size_31681 = glam_size(_frontier_alt_31579, 0)
                    __unvisited_alt_31595_size_31682 = glam_size(_unvisited_alt_31595, 0)
                    __frontier_alt_31579_size_31683 = glam_size(_frontier_alt_31579, 1)
                    _G_size_31684 = glam_size(G, 0)
                    __unvisited_alt_31595_stored_31686 = glam_dimension_size(_unvisited_alt_31595, 1)
                    __frontier_31555_est_31687 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_31555_use_dense_31678 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31678, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9c566a01ed3f4536b09e211faf2ce83d(__frontier_alt_31579_size_31681, __unvisited_alt_31595_size_31682, __frontier_alt_31579_size_31683, _G_size_31684, _G_stored_31685, __unvisited_alt_31595_stored_31686, ___frontier_31555_alt_31643_size_31679, ___frontier_31555_alt_31643_size_31680, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_est_31687, __frontier_31555_use_dense_31678)
                    ___frontier_31555_alt_31643_size_31679 = glam_release!(___frontier_31555_alt_31643_size_31679, glam_args)
                    ___frontier_31555_alt_31643_size_31680 = glam_release!(___frontier_31555_alt_31643_size_31680, glam_args)
                    __frontier_31555_est_31687 = glam_release!(__frontier_31555_est_31687, glam_args)
                    __frontier_alt_31579_size_31681 = glam_release!(__frontier_alt_31579_size_31681, glam_args)
                    __frontier_alt_31579_size_31683 = glam_release!(__frontier_alt_31579_size_31683, glam_args)
                    __unvisited_alt_31595_size_31682 = glam_release!(__unvisited_alt_31595_size_31682, glam_args)
                    __unvisited_alt_31595_stored_31686 = glam_release!(__unvisited_alt_31595_stored_31686, glam_args)
                    _G_size_31684 = glam_release!(_G_size_31684, glam_args)
                    if __frontier_31555_use_dense_31678[]
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
                        __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
                        __frontier_31555_alt_31643 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_31579, 0), finch_size(G, 1), ))
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_31555_alt_31643_nnz_count_31647_local_34684 = Finch.Scalar{0, Int64}(0)
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_31555_alt_31643_nnz_count_31647, ) = kernel_07f739831f3f4c01b3f982f25765de76(_frontier_alt_31579, G, _unvisited_alt_31595, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_in_dense_31598, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, ____frontier_31555_alt_31643_nnz_count_31647_local_34684, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), finch_size(G, 1))
                        ____frontier_31555_alt_31643_nnz_count_31647_local_34684 = glam_release!(____frontier_31555_alt_31643_nnz_count_31647_local_34684, glam_args)
                        __frontier_31555_use_dense_31678 = glam_release!(__frontier_31555_use_dense_31678, glam_args)
                        ___frontier_31555_alt_31643_stored_31688 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
                        ___frontier_31555_alt_31643_stored_31689 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
                        ___frontier_31555_alt_31643_size_31690 = glam_size(__frontier_31555_alt_31643, 0)
                        ___frontier_31555_alt_31643_size_31691 = glam_size(__frontier_31555_alt_31643, 1)
                        __frontier_31555_use_dense_31678 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_31555_to_sparse_31692 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_to_sparse_31692, __frontier_31555_use_dense_31678, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d785495acb0548e8a1ed75ae15c4bd0d(___frontier_31555_alt_31643_stored_31688, ___frontier_31555_alt_31643_stored_31689, ___frontier_31555_alt_31643_size_31690, ___frontier_31555_alt_31643_size_31691, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_use_dense_31678, __frontier_31555_to_sparse_31692)
                        ___frontier_31555_alt_31643_size_31690 = glam_release!(___frontier_31555_alt_31643_size_31690, glam_args)
                        ___frontier_31555_alt_31643_size_31691 = glam_release!(___frontier_31555_alt_31643_size_31691, glam_args)
                        ___frontier_31555_alt_31643_stored_31688 = glam_release!(___frontier_31555_alt_31643_stored_31688, glam_args)
                        ___frontier_31555_alt_31643_stored_31689 = glam_release!(___frontier_31555_alt_31643_stored_31689, glam_args)
                        if __frontier_31555_to_sparse_31692[]
                            __frontier_31555_to_sparse_31692 = glam_release!(__frontier_31555_to_sparse_31692, glam_args)
                            _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                            _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31678, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fcf8ddd8be6444a5b5c13480cd15273e(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_use_dense_31678, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                        else
                            __frontier_31555_to_sparse_31692 = glam_release!(__frontier_31555_to_sparse_31692, glam_args)
                        end
                    else
                        _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                        _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_31579, 0), finch_size(G, 1), ))
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31678, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bbc4e8e531474585bd14a3799ced0d95(_frontier_alt_31579, G, _unvisited_alt_31595, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31678, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _unvisited_in_dense_31598, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), finch_size(G, 1))
                    end
                    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b587529a5e524ca5aacb0e9857d85e2e(__frontier_31555_use_dense_31678, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_in_dense_31646)
                    __frontier_31555_use_dense_31678 = glam_release!(__frontier_31555_use_dense_31678, glam_args)
                else
                    _push_pull_condition_31578 = glam_release!(_push_pull_condition_31578, glam_args)
                    ___frontier_31555_alt_31643_size_31694 = glam_size(__frontier_31555_alt_31643, 0)
                    ___frontier_31555_alt_31643_size_31695 = glam_size(__frontier_31555_alt_31643, 1)
                    __frontier_alt_31579_size_31696 = glam_size(_frontier_alt_31579, 0)
                    __unvisited_alt_31595_size_31697 = glam_size(_unvisited_alt_31595, 0)
                    __G_T_31566_size_31698 = glam_size(_G_T_31566, 0)
                    __unvisited_alt_31595_stored_31699 = glam_dimension_size(_unvisited_alt_31595, 1)
                    __frontier_alt_31579_size_31700 = glam_size(_frontier_alt_31579, 1)
                    __frontier_31555_est_31702 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_31555_use_dense_31693 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31693, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fb333b662e374e53b0d22202536d6f98(__frontier_alt_31579_size_31696, __unvisited_alt_31595_size_31697, __G_T_31566_size_31698, __unvisited_alt_31595_stored_31699, __frontier_alt_31579_size_31700, __G_T_31566_stored_31701, ___frontier_31555_alt_31643_size_31694, ___frontier_31555_alt_31643_size_31695, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_est_31702, __frontier_31555_use_dense_31693)
                    ___frontier_31555_alt_31643_size_31694 = glam_release!(___frontier_31555_alt_31643_size_31694, glam_args)
                    ___frontier_31555_alt_31643_size_31695 = glam_release!(___frontier_31555_alt_31643_size_31695, glam_args)
                    __G_T_31566_size_31698 = glam_release!(__G_T_31566_size_31698, glam_args)
                    __frontier_31555_est_31702 = glam_release!(__frontier_31555_est_31702, glam_args)
                    __frontier_alt_31579_size_31696 = glam_release!(__frontier_alt_31579_size_31696, glam_args)
                    __frontier_alt_31579_size_31700 = glam_release!(__frontier_alt_31579_size_31700, glam_args)
                    __unvisited_alt_31595_size_31697 = glam_release!(__unvisited_alt_31595_size_31697, glam_args)
                    __unvisited_alt_31595_stored_31699 = glam_release!(__unvisited_alt_31595_stored_31699, glam_args)
                    if __frontier_31555_use_dense_31693[]
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
                        __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
                        __frontier_31555_alt_31643 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_31579, 0), finch_size(_G_T_31566, 0), ))
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_35125 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_31555_alt_31643_nnz_count_31647_local_35212 = Finch.Scalar{0, Int64}(0)
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_31555_alt_31643_nnz_count_31647, ) = kernel_48a6483c1ffc4d36aa09e2f71c295c1c(_frontier_alt_31579, _G_T_31566, _unvisited_alt_31595, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, _short_circuit_35125, ____frontier_31555_alt_31643_nnz_count_31647_local_35212, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), finch_size(_G_T_31566, 0))
                        ____frontier_31555_alt_31643_nnz_count_31647_local_35212 = glam_release!(____frontier_31555_alt_31643_nnz_count_31647_local_35212, glam_args)
                        __frontier_31555_use_dense_31693 = glam_release!(__frontier_31555_use_dense_31693, glam_args)
                        _short_circuit_35125 = glam_release!(_short_circuit_35125, glam_args)
                        ___frontier_31555_alt_31643_stored_31703 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
                        ___frontier_31555_alt_31643_stored_31704 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
                        ___frontier_31555_alt_31643_size_31705 = glam_size(__frontier_31555_alt_31643, 0)
                        ___frontier_31555_alt_31643_size_31706 = glam_size(__frontier_31555_alt_31643, 1)
                        __frontier_31555_use_dense_31693 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_31555_to_sparse_31707 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_to_sparse_31707, __frontier_31555_use_dense_31693, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d785495acb0548e8a1ed75ae15c4bd0d(___frontier_31555_alt_31643_stored_31703, ___frontier_31555_alt_31643_stored_31704, ___frontier_31555_alt_31643_size_31705, ___frontier_31555_alt_31643_size_31706, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_use_dense_31693, __frontier_31555_to_sparse_31707)
                        ___frontier_31555_alt_31643_size_31705 = glam_release!(___frontier_31555_alt_31643_size_31705, glam_args)
                        ___frontier_31555_alt_31643_size_31706 = glam_release!(___frontier_31555_alt_31643_size_31706, glam_args)
                        ___frontier_31555_alt_31643_stored_31703 = glam_release!(___frontier_31555_alt_31643_stored_31703, glam_args)
                        ___frontier_31555_alt_31643_stored_31704 = glam_release!(___frontier_31555_alt_31643_stored_31704, glam_args)
                        if __frontier_31555_to_sparse_31707[]
                            __frontier_31555_to_sparse_31707 = glam_release!(__frontier_31555_to_sparse_31707, glam_args)
                            _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                            _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31693, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fcf8ddd8be6444a5b5c13480cd15273e(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_use_dense_31693, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                        else
                            __frontier_31555_to_sparse_31707 = glam_release!(__frontier_31555_to_sparse_31707, glam_args)
                        end
                    else
                        _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                        _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_31579, 0), finch_size(_G_T_31566, 0), ))
                        _short_circuit_35215 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31693, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d7134b7f6ccd44838208e66c50ff23ea(_frontier_alt_31579, _G_T_31566, _unvisited_alt_31595, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31693, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, _short_circuit_35215, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), finch_size(_G_T_31566, 0))
                        _short_circuit_35215 = glam_release!(_short_circuit_35215, glam_args)
                    end
                    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b587529a5e524ca5aacb0e9857d85e2e(__frontier_31555_use_dense_31693, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_in_dense_31646)
                    __frontier_31555_use_dense_31693 = glam_release!(__frontier_31555_use_dense_31693, glam_args)
                end
            end
        else
            _frontier_in_dense_31582 = glam_release!(_frontier_in_dense_31582, glam_args)
            _init_arg_31562 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_31562_local_32308 = Finch.Scalar{0, Int64}(0)
            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9dbad7930d134e65a3754b551a4c3abc(paths, frontier, d, H, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, W, bc_update, nS0, unvisited, upd, _init_arg_31562, __init_arg_31562_local_32308, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_31562_local_32308 = glam_release!(__init_arg_31562_local_32308, glam_args)
            _init_arg_31562 = glam_release!(_init_arg_31562, glam_args)
            if _unvisited_in_dense_31598[]
                _unvisited_in_dense_31598 = glam_release!(_unvisited_in_dense_31598, glam_args)
                _unvisited_size_31622 = glam_size(unvisited, 0)
                _unvisited_size_31623 = glam_size(unvisited, 1)
                _unvisited_stored_31624 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                _unvisited_stored_31625 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                _unvisited_est_31626 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_31621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4516627119e546a785f2703d8745e3c6(_unvisited_stored_31624, _unvisited_stored_31625, _unvisited_size_31622, _unvisited_size_31623, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_31626, _unvisited_use_dense_31621)
                _unvisited_est_31626 = glam_release!(_unvisited_est_31626, glam_args)
                _unvisited_size_31622 = glam_release!(_unvisited_size_31622, glam_args)
                _unvisited_size_31623 = glam_release!(_unvisited_size_31623, glam_args)
                _unvisited_stored_31624 = glam_release!(_unvisited_stored_31624, glam_args)
                _unvisited_stored_31625 = glam_release!(_unvisited_stored_31625, glam_args)
                if _unvisited_use_dense_31621[]
                    _unvisited_nnz_delta_35729 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_35729_local_35815 = Finch.Scalar{0, Int64}(0)
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_31599, ) = kernel_8d4a612ebe064639bb0e1a6ff8282c3a(unvisited, frontier, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_31599, _unvisited_nnz_delta_35729, __unvisited_nnz_delta_35729_local_35815, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_35729_local_35815 = glam_release!(__unvisited_nnz_delta_35729_local_35815, glam_args)
                    _unvisited_nnz_delta_35729 = glam_release!(_unvisited_nnz_delta_35729, glam_args)
                    _unvisited_use_dense_31621 = glam_release!(_unvisited_use_dense_31621, glam_args)
                    _unvisited_stored_31627 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                    _unvisited_stored_31628 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                    _unvisited_size_31629 = glam_size(unvisited, 0)
                    _unvisited_size_31630 = glam_size(unvisited, 1)
                    _unvisited_use_dense_31621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_31631 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_to_sparse_31631, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3573ac0469634fb7b685da660750508a(_unvisited_stored_31627, _unvisited_stored_31628, _unvisited_size_31629, _unvisited_size_31630, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_31621, _unvisited_to_sparse_31631)
                    _unvisited_size_31629 = glam_release!(_unvisited_size_31629, glam_args)
                    _unvisited_size_31630 = glam_release!(_unvisited_size_31630, glam_args)
                    _unvisited_stored_31627 = glam_release!(_unvisited_stored_31627, glam_args)
                    _unvisited_stored_31628 = glam_release!(_unvisited_stored_31628, glam_args)
                    if _unvisited_to_sparse_31631[]
                        _unvisited_to_sparse_31631 = glam_release!(_unvisited_to_sparse_31631, glam_args)
                        _unvisited_alt_31595 = glam_release!(_unvisited_alt_31595, glam_args)
                        _unvisited_alt_31595 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_248071204d074d6fb3e67420a7d7df3f(unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_31595, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_31631 = glam_release!(_unvisited_to_sparse_31631, glam_args)
                    end
                else
                    _unvisited_alt_31595 = glam_release!(_unvisited_alt_31595, glam_args)
                    _unvisited_alt_31595 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7d0d72eef3d3432f8a8348cb1a56f73c(unvisited, frontier, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_use_dense_31621, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_31595, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_31598 = glam_release!(_unvisited_in_dense_31598, glam_args)
                _unvisited_size_31632 = glam_size(unvisited, 0)
                _unvisited_size_31633 = glam_size(unvisited, 1)
                __unvisited_alt_31595_stored_31634 = glam_dimension_size(_unvisited_alt_31595, 0)
                __unvisited_alt_31595_stored_31635 = glam_dimension_size(_unvisited_alt_31595, 1)
                _unvisited_est_31636 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_31621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4516627119e546a785f2703d8745e3c6(__unvisited_alt_31595_stored_31634, __unvisited_alt_31595_stored_31635, _unvisited_size_31632, _unvisited_size_31633, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_31636, _unvisited_use_dense_31621)
                __unvisited_alt_31595_stored_31634 = glam_release!(__unvisited_alt_31595_stored_31634, glam_args)
                __unvisited_alt_31595_stored_31635 = glam_release!(__unvisited_alt_31595_stored_31635, glam_args)
                _unvisited_est_31636 = glam_release!(_unvisited_est_31636, glam_args)
                _unvisited_size_31632 = glam_release!(_unvisited_size_31632, glam_args)
                _unvisited_size_31633 = glam_release!(_unvisited_size_31633, glam_args)
                if _unvisited_use_dense_31621[]
                    _unvisited_nnz_count_31599 = glam_release!(_unvisited_nnz_count_31599, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_31595, 0), finch_size(_unvisited_alt_31595, 1), ))
                    _unvisited_nnz_count_31599 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_31599_local_36239 = Finch.Scalar{0, Int64}(0)
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_31599, ) = kernel_4f41fb418f4149199cdec8cb32a1f824(_unvisited_alt_31595, frontier, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_31599, __unvisited_nnz_count_31599_local_36239, finch_size(_unvisited_alt_31595, 0), finch_size(_unvisited_alt_31595, 1))
                    __unvisited_nnz_count_31599_local_36239 = glam_release!(__unvisited_nnz_count_31599_local_36239, glam_args)
                    _unvisited_use_dense_31621 = glam_release!(_unvisited_use_dense_31621, glam_args)
                    _unvisited_stored_31637 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                    _unvisited_stored_31638 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                    _unvisited_size_31639 = glam_size(unvisited, 0)
                    _unvisited_size_31640 = glam_size(unvisited, 1)
                    _unvisited_use_dense_31621 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_31641 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_to_sparse_31641, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3573ac0469634fb7b685da660750508a(_unvisited_stored_31637, _unvisited_stored_31638, _unvisited_size_31639, _unvisited_size_31640, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_31621, _unvisited_to_sparse_31641)
                    _unvisited_size_31639 = glam_release!(_unvisited_size_31639, glam_args)
                    _unvisited_size_31640 = glam_release!(_unvisited_size_31640, glam_args)
                    _unvisited_stored_31637 = glam_release!(_unvisited_stored_31637, glam_args)
                    _unvisited_stored_31638 = glam_release!(_unvisited_stored_31638, glam_args)
                    if _unvisited_to_sparse_31641[]
                        _unvisited_to_sparse_31641 = glam_release!(_unvisited_to_sparse_31641, glam_args)
                        _unvisited_alt_31595 = glam_release!(_unvisited_alt_31595, glam_args)
                        _unvisited_alt_31595 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_248071204d074d6fb3e67420a7d7df3f(unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_31595, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_31641 = glam_release!(_unvisited_to_sparse_31641, glam_args)
                    end
                else
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_feb515727e7444488bb2afaa2fed2cac(_unvisited_alt_31595, frontier, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_use_dense_31621, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_31595, 0), finch_size(_unvisited_alt_31595, 1))
                end
            end
            _unvisited_in_dense_31598 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, _unvisited_use_dense_31621, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f82f463eebcc46de97f1c29212a7b4d0(_unvisited_use_dense_31621, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_31598)
            _frontier_stored_31567 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_31621[]
                _unvisited_use_dense_31621 = glam_release!(_unvisited_use_dense_31621, glam_args)
                _unvisited_stored_31568 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                _frontier_stored_31569 = glam_dimension_size(frontier, 1)
                _G_size_31570 = glam_size(G, 0)
                _unvisited_stored_31572 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                __G_T_31566_size_31573 = glam_size(_G_T_31566, 0)
                _frontier_size_31575 = glam_size(frontier, 1)
                _push_pull_cost_31576 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_31577 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_31578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _push_pull_condition_31578, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4030df8e4ef94af3bf03008d47e5ed58(_frontier_stored_31567, _unvisited_stored_31568, _frontier_stored_31569, _G_size_31570, _G_stored_31571, _unvisited_stored_31572, __G_T_31566_size_31573, __G_T_31566_stored_31574, _frontier_size_31575, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_31576, _push_pull_cost_31577, _push_pull_condition_31578)
                __G_T_31566_size_31573 = glam_release!(__G_T_31566_size_31573, glam_args)
                _G_size_31570 = glam_release!(_G_size_31570, glam_args)
                _frontier_size_31575 = glam_release!(_frontier_size_31575, glam_args)
                _frontier_stored_31567 = glam_release!(_frontier_stored_31567, glam_args)
                _frontier_stored_31569 = glam_release!(_frontier_stored_31569, glam_args)
                _push_pull_cost_31576 = glam_release!(_push_pull_cost_31576, glam_args)
                _push_pull_cost_31577 = glam_release!(_push_pull_cost_31577, glam_args)
                _unvisited_stored_31568 = glam_release!(_unvisited_stored_31568, glam_args)
                _unvisited_stored_31572 = glam_release!(_unvisited_stored_31572, glam_args)
                if _push_pull_condition_31578[]
                    _push_pull_condition_31578 = glam_release!(_push_pull_condition_31578, glam_args)
                    ___frontier_31555_alt_31643_size_31709 = glam_size(__frontier_31555_alt_31643, 0)
                    ___frontier_31555_alt_31643_size_31710 = glam_size(__frontier_31555_alt_31643, 1)
                    _frontier_stored_31711 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_31712 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                    _frontier_stored_31713 = glam_dimension_size(frontier, 1)
                    _G_size_31714 = glam_size(G, 0)
                    _unvisited_stored_31716 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                    __frontier_31555_est_31717 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_31555_use_dense_31708 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31708, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5e95e00f057b4ef4a75c457f49ff21cc(_frontier_stored_31711, _unvisited_stored_31712, _frontier_stored_31713, _G_size_31714, _G_stored_31715, _unvisited_stored_31716, ___frontier_31555_alt_31643_size_31709, ___frontier_31555_alt_31643_size_31710, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_est_31717, __frontier_31555_use_dense_31708)
                    ___frontier_31555_alt_31643_size_31709 = glam_release!(___frontier_31555_alt_31643_size_31709, glam_args)
                    ___frontier_31555_alt_31643_size_31710 = glam_release!(___frontier_31555_alt_31643_size_31710, glam_args)
                    __frontier_31555_est_31717 = glam_release!(__frontier_31555_est_31717, glam_args)
                    _G_size_31714 = glam_release!(_G_size_31714, glam_args)
                    _frontier_stored_31711 = glam_release!(_frontier_stored_31711, glam_args)
                    _frontier_stored_31713 = glam_release!(_frontier_stored_31713, glam_args)
                    _unvisited_stored_31712 = glam_release!(_unvisited_stored_31712, glam_args)
                    _unvisited_stored_31716 = glam_release!(_unvisited_stored_31716, glam_args)
                    if __frontier_31555_use_dense_31708[]
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
                        __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
                        __frontier_31555_alt_31643 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_31555_alt_31643_nnz_count_31647_local_36775 = Finch.Scalar{0, Int64}(0)
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_31555_alt_31643_nnz_count_31647, ) = kernel_c7d4c25b8038447f8cfde7efdfdb6c36(frontier, G, unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, H, W, bc_update, d, nS0, paths, upd, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, ____frontier_31555_alt_31643_nnz_count_31647_local_36775, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_31555_alt_31643_nnz_count_31647_local_36775 = glam_release!(____frontier_31555_alt_31643_nnz_count_31647_local_36775, glam_args)
                        __frontier_31555_use_dense_31708 = glam_release!(__frontier_31555_use_dense_31708, glam_args)
                        ___frontier_31555_alt_31643_stored_31718 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
                        ___frontier_31555_alt_31643_stored_31719 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
                        ___frontier_31555_alt_31643_size_31720 = glam_size(__frontier_31555_alt_31643, 0)
                        ___frontier_31555_alt_31643_size_31721 = glam_size(__frontier_31555_alt_31643, 1)
                        __frontier_31555_use_dense_31708 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_31555_to_sparse_31722 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_to_sparse_31722, __frontier_31555_use_dense_31708, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d785495acb0548e8a1ed75ae15c4bd0d(___frontier_31555_alt_31643_stored_31718, ___frontier_31555_alt_31643_stored_31719, ___frontier_31555_alt_31643_size_31720, ___frontier_31555_alt_31643_size_31721, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_use_dense_31708, __frontier_31555_to_sparse_31722)
                        ___frontier_31555_alt_31643_size_31720 = glam_release!(___frontier_31555_alt_31643_size_31720, glam_args)
                        ___frontier_31555_alt_31643_size_31721 = glam_release!(___frontier_31555_alt_31643_size_31721, glam_args)
                        ___frontier_31555_alt_31643_stored_31718 = glam_release!(___frontier_31555_alt_31643_stored_31718, glam_args)
                        ___frontier_31555_alt_31643_stored_31719 = glam_release!(___frontier_31555_alt_31643_stored_31719, glam_args)
                        if __frontier_31555_to_sparse_31722[]
                            __frontier_31555_to_sparse_31722 = glam_release!(__frontier_31555_to_sparse_31722, glam_args)
                            _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                            _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31708, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fcf8ddd8be6444a5b5c13480cd15273e(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_use_dense_31708, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                        else
                            __frontier_31555_to_sparse_31722 = glam_release!(__frontier_31555_to_sparse_31722, glam_args)
                        end
                    else
                        _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                        _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31708, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_81a77fdff18141b8afb32ce6d0811776(frontier, G, unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31708, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, H, W, bc_update, d, nS0, paths, upd, _frontier_31555, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b587529a5e524ca5aacb0e9857d85e2e(__frontier_31555_use_dense_31708, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_in_dense_31646)
                    __frontier_31555_use_dense_31708 = glam_release!(__frontier_31555_use_dense_31708, glam_args)
                else
                    _push_pull_condition_31578 = glam_release!(_push_pull_condition_31578, glam_args)
                    ___frontier_31555_alt_31643_size_31724 = glam_size(__frontier_31555_alt_31643, 0)
                    ___frontier_31555_alt_31643_size_31725 = glam_size(__frontier_31555_alt_31643, 1)
                    _frontier_stored_31726 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_31727 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 0)
                    __G_T_31566_size_31728 = glam_size(_G_T_31566, 0)
                    _unvisited_stored_31729 = glam_nnz(unvisited, _unvisited_nnz_count_31599, 1)
                    _frontier_stored_31730 = glam_dimension_size(frontier, 1)
                    _frontier_size_31732 = glam_size(frontier, 1)
                    __frontier_31555_est_31733 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_31555_use_dense_31723 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31723, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_00cb47f3210441ff9c60db29de00d06f(_frontier_stored_31726, _unvisited_stored_31727, __G_T_31566_size_31728, _unvisited_stored_31729, _frontier_stored_31730, __G_T_31566_stored_31731, _frontier_size_31732, ___frontier_31555_alt_31643_size_31724, ___frontier_31555_alt_31643_size_31725, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_est_31733, __frontier_31555_use_dense_31723)
                    ___frontier_31555_alt_31643_size_31724 = glam_release!(___frontier_31555_alt_31643_size_31724, glam_args)
                    ___frontier_31555_alt_31643_size_31725 = glam_release!(___frontier_31555_alt_31643_size_31725, glam_args)
                    __G_T_31566_size_31728 = glam_release!(__G_T_31566_size_31728, glam_args)
                    __frontier_31555_est_31733 = glam_release!(__frontier_31555_est_31733, glam_args)
                    _frontier_size_31732 = glam_release!(_frontier_size_31732, glam_args)
                    _frontier_stored_31726 = glam_release!(_frontier_stored_31726, glam_args)
                    _frontier_stored_31730 = glam_release!(_frontier_stored_31730, glam_args)
                    _unvisited_stored_31727 = glam_release!(_unvisited_stored_31727, glam_args)
                    _unvisited_stored_31729 = glam_release!(_unvisited_stored_31729, glam_args)
                    if __frontier_31555_use_dense_31723[]
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
                        __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
                        __frontier_31555_alt_31643 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_31566, 0), ))
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_37218 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_31555_alt_31643_nnz_count_31647_local_37305 = Finch.Scalar{0, Int64}(0)
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_31555_alt_31643_nnz_count_31647, ) = kernel_946d30898ab8437aa9994e0f33355d44(frontier, _G_T_31566, unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, upd, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, _short_circuit_37218, ____frontier_31555_alt_31643_nnz_count_31647_local_37305, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_31566, 0))
                        ____frontier_31555_alt_31643_nnz_count_31647_local_37305 = glam_release!(____frontier_31555_alt_31643_nnz_count_31647_local_37305, glam_args)
                        __frontier_31555_use_dense_31723 = glam_release!(__frontier_31555_use_dense_31723, glam_args)
                        _short_circuit_37218 = glam_release!(_short_circuit_37218, glam_args)
                        ___frontier_31555_alt_31643_stored_31734 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
                        ___frontier_31555_alt_31643_stored_31735 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
                        ___frontier_31555_alt_31643_size_31736 = glam_size(__frontier_31555_alt_31643, 0)
                        ___frontier_31555_alt_31643_size_31737 = glam_size(__frontier_31555_alt_31643, 1)
                        __frontier_31555_use_dense_31723 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_31555_to_sparse_31738 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_to_sparse_31738, __frontier_31555_use_dense_31723, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d785495acb0548e8a1ed75ae15c4bd0d(___frontier_31555_alt_31643_stored_31734, ___frontier_31555_alt_31643_stored_31735, ___frontier_31555_alt_31643_size_31736, ___frontier_31555_alt_31643_size_31737, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_use_dense_31723, __frontier_31555_to_sparse_31738)
                        ___frontier_31555_alt_31643_size_31736 = glam_release!(___frontier_31555_alt_31643_size_31736, glam_args)
                        ___frontier_31555_alt_31643_size_31737 = glam_release!(___frontier_31555_alt_31643_size_31737, glam_args)
                        ___frontier_31555_alt_31643_stored_31734 = glam_release!(___frontier_31555_alt_31643_stored_31734, glam_args)
                        ___frontier_31555_alt_31643_stored_31735 = glam_release!(___frontier_31555_alt_31643_stored_31735, glam_args)
                        if __frontier_31555_to_sparse_31738[]
                            __frontier_31555_to_sparse_31738 = glam_release!(__frontier_31555_to_sparse_31738, glam_args)
                            _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                            _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31723, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fcf8ddd8be6444a5b5c13480cd15273e(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_use_dense_31723, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                        else
                            __frontier_31555_to_sparse_31738 = glam_release!(__frontier_31555_to_sparse_31738, glam_args)
                        end
                    else
                        _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                        _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_31566, 0), ))
                        _short_circuit_37308 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31723, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5f4cf8b7c9464766a4ff4451c8ff4d48(frontier, _G_T_31566, unvisited, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31723, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, upd, _frontier_31555, _short_circuit_37308, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_31566, 0))
                        _short_circuit_37308 = glam_release!(_short_circuit_37308, glam_args)
                    end
                    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b587529a5e524ca5aacb0e9857d85e2e(__frontier_31555_use_dense_31723, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_in_dense_31646)
                    __frontier_31555_use_dense_31723 = glam_release!(__frontier_31555_use_dense_31723, glam_args)
                end
            else
                _unvisited_use_dense_31621 = glam_release!(_unvisited_use_dense_31621, glam_args)
                _unvisited_stored_31568 = glam_dimension_size(_unvisited_alt_31595, 0)
                _frontier_stored_31569 = glam_dimension_size(frontier, 1)
                _G_size_31570 = glam_size(G, 0)
                _unvisited_stored_31572 = glam_dimension_size(_unvisited_alt_31595, 1)
                __G_T_31566_size_31573 = glam_size(_G_T_31566, 0)
                _frontier_size_31575 = glam_size(frontier, 1)
                _push_pull_cost_31576 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_31577 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_31578 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _push_pull_condition_31578, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4030df8e4ef94af3bf03008d47e5ed58(_frontier_stored_31567, _unvisited_stored_31568, _frontier_stored_31569, _G_size_31570, _G_stored_31571, _unvisited_stored_31572, __G_T_31566_size_31573, __G_T_31566_stored_31574, _frontier_size_31575, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_31576, _push_pull_cost_31577, _push_pull_condition_31578)
                __G_T_31566_size_31573 = glam_release!(__G_T_31566_size_31573, glam_args)
                _G_size_31570 = glam_release!(_G_size_31570, glam_args)
                _frontier_size_31575 = glam_release!(_frontier_size_31575, glam_args)
                _frontier_stored_31567 = glam_release!(_frontier_stored_31567, glam_args)
                _frontier_stored_31569 = glam_release!(_frontier_stored_31569, glam_args)
                _push_pull_cost_31576 = glam_release!(_push_pull_cost_31576, glam_args)
                _push_pull_cost_31577 = glam_release!(_push_pull_cost_31577, glam_args)
                _unvisited_stored_31568 = glam_release!(_unvisited_stored_31568, glam_args)
                _unvisited_stored_31572 = glam_release!(_unvisited_stored_31572, glam_args)
                if _push_pull_condition_31578[]
                    _push_pull_condition_31578 = glam_release!(_push_pull_condition_31578, glam_args)
                    ___frontier_31555_alt_31643_size_31740 = glam_size(__frontier_31555_alt_31643, 0)
                    ___frontier_31555_alt_31643_size_31741 = glam_size(__frontier_31555_alt_31643, 1)
                    _frontier_stored_31742 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_31595_size_31743 = glam_size(_unvisited_alt_31595, 0)
                    _frontier_stored_31744 = glam_dimension_size(frontier, 1)
                    _G_size_31745 = glam_size(G, 0)
                    __unvisited_alt_31595_stored_31747 = glam_dimension_size(_unvisited_alt_31595, 1)
                    __frontier_31555_est_31748 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_31555_use_dense_31739 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31739, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1ac96bcae06941bda100b3990d5cc9d9(_frontier_stored_31742, __unvisited_alt_31595_size_31743, _frontier_stored_31744, _G_size_31745, _G_stored_31746, __unvisited_alt_31595_stored_31747, ___frontier_31555_alt_31643_size_31740, ___frontier_31555_alt_31643_size_31741, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_est_31748, __frontier_31555_use_dense_31739)
                    ___frontier_31555_alt_31643_size_31740 = glam_release!(___frontier_31555_alt_31643_size_31740, glam_args)
                    ___frontier_31555_alt_31643_size_31741 = glam_release!(___frontier_31555_alt_31643_size_31741, glam_args)
                    __frontier_31555_est_31748 = glam_release!(__frontier_31555_est_31748, glam_args)
                    __unvisited_alt_31595_size_31743 = glam_release!(__unvisited_alt_31595_size_31743, glam_args)
                    __unvisited_alt_31595_stored_31747 = glam_release!(__unvisited_alt_31595_stored_31747, glam_args)
                    _G_size_31745 = glam_release!(_G_size_31745, glam_args)
                    _frontier_stored_31742 = glam_release!(_frontier_stored_31742, glam_args)
                    _frontier_stored_31744 = glam_release!(_frontier_stored_31744, glam_args)
                    if __frontier_31555_use_dense_31739[]
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
                        __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
                        __frontier_31555_alt_31643 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_31555_alt_31643_nnz_count_31647_local_37934 = Finch.Scalar{0, Int64}(0)
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_31555_alt_31643_nnz_count_31647, ) = kernel_6542352a32bc4f8180344c4afe9a0dba(frontier, G, _unvisited_alt_31595, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_in_dense_31598, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, ____frontier_31555_alt_31643_nnz_count_31647_local_37934, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_31555_alt_31643_nnz_count_31647_local_37934 = glam_release!(____frontier_31555_alt_31643_nnz_count_31647_local_37934, glam_args)
                        __frontier_31555_use_dense_31739 = glam_release!(__frontier_31555_use_dense_31739, glam_args)
                        ___frontier_31555_alt_31643_stored_31749 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
                        ___frontier_31555_alt_31643_stored_31750 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
                        ___frontier_31555_alt_31643_size_31751 = glam_size(__frontier_31555_alt_31643, 0)
                        ___frontier_31555_alt_31643_size_31752 = glam_size(__frontier_31555_alt_31643, 1)
                        __frontier_31555_use_dense_31739 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_31555_to_sparse_31753 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_to_sparse_31753, __frontier_31555_use_dense_31739, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d785495acb0548e8a1ed75ae15c4bd0d(___frontier_31555_alt_31643_stored_31749, ___frontier_31555_alt_31643_stored_31750, ___frontier_31555_alt_31643_size_31751, ___frontier_31555_alt_31643_size_31752, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_use_dense_31739, __frontier_31555_to_sparse_31753)
                        ___frontier_31555_alt_31643_size_31751 = glam_release!(___frontier_31555_alt_31643_size_31751, glam_args)
                        ___frontier_31555_alt_31643_size_31752 = glam_release!(___frontier_31555_alt_31643_size_31752, glam_args)
                        ___frontier_31555_alt_31643_stored_31749 = glam_release!(___frontier_31555_alt_31643_stored_31749, glam_args)
                        ___frontier_31555_alt_31643_stored_31750 = glam_release!(___frontier_31555_alt_31643_stored_31750, glam_args)
                        if __frontier_31555_to_sparse_31753[]
                            __frontier_31555_to_sparse_31753 = glam_release!(__frontier_31555_to_sparse_31753, glam_args)
                            _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                            _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31739, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fcf8ddd8be6444a5b5c13480cd15273e(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_use_dense_31739, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                        else
                            __frontier_31555_to_sparse_31753 = glam_release!(__frontier_31555_to_sparse_31753, glam_args)
                        end
                    else
                        _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                        _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31739, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1b04ced963ed4e419c160eb4369a3a8b(frontier, G, _unvisited_alt_31595, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31739, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_in_dense_31598, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_31555, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b587529a5e524ca5aacb0e9857d85e2e(__frontier_31555_use_dense_31739, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_in_dense_31646)
                    __frontier_31555_use_dense_31739 = glam_release!(__frontier_31555_use_dense_31739, glam_args)
                else
                    _push_pull_condition_31578 = glam_release!(_push_pull_condition_31578, glam_args)
                    ___frontier_31555_alt_31643_size_31755 = glam_size(__frontier_31555_alt_31643, 0)
                    ___frontier_31555_alt_31643_size_31756 = glam_size(__frontier_31555_alt_31643, 1)
                    _frontier_stored_31757 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_31595_size_31758 = glam_size(_unvisited_alt_31595, 0)
                    __G_T_31566_size_31759 = glam_size(_G_T_31566, 0)
                    __unvisited_alt_31595_stored_31760 = glam_dimension_size(_unvisited_alt_31595, 1)
                    _frontier_stored_31761 = glam_dimension_size(frontier, 1)
                    _frontier_size_31763 = glam_size(frontier, 1)
                    __frontier_31555_est_31764 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_31555_use_dense_31754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31754, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_002361d29d254143b48f224624381b70(_frontier_stored_31757, __unvisited_alt_31595_size_31758, __G_T_31566_size_31759, __unvisited_alt_31595_stored_31760, _frontier_stored_31761, __G_T_31566_stored_31762, _frontier_size_31763, ___frontier_31555_alt_31643_size_31755, ___frontier_31555_alt_31643_size_31756, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_est_31764, __frontier_31555_use_dense_31754)
                    ___frontier_31555_alt_31643_size_31755 = glam_release!(___frontier_31555_alt_31643_size_31755, glam_args)
                    ___frontier_31555_alt_31643_size_31756 = glam_release!(___frontier_31555_alt_31643_size_31756, glam_args)
                    __G_T_31566_size_31759 = glam_release!(__G_T_31566_size_31759, glam_args)
                    __frontier_31555_est_31764 = glam_release!(__frontier_31555_est_31764, glam_args)
                    __unvisited_alt_31595_size_31758 = glam_release!(__unvisited_alt_31595_size_31758, glam_args)
                    __unvisited_alt_31595_stored_31760 = glam_release!(__unvisited_alt_31595_stored_31760, glam_args)
                    _frontier_size_31763 = glam_release!(_frontier_size_31763, glam_args)
                    _frontier_stored_31757 = glam_release!(_frontier_stored_31757, glam_args)
                    _frontier_stored_31761 = glam_release!(_frontier_stored_31761, glam_args)
                    if __frontier_31555_use_dense_31754[]
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
                        __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
                        __frontier_31555_alt_31643 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_31566, 0), ))
                        ___frontier_31555_alt_31643_nnz_count_31647 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_38377 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_31555_alt_31643_nnz_count_31647_local_38464 = Finch.Scalar{0, Int64}(0)
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_31555_alt_31643_nnz_count_31647, ) = kernel_3b789a5009be4999b1796fe0fc69cbc6(frontier, _G_T_31566, _unvisited_alt_31595, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, _short_circuit_38377, ____frontier_31555_alt_31643_nnz_count_31647_local_38464, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_31566, 0))
                        ____frontier_31555_alt_31643_nnz_count_31647_local_38464 = glam_release!(____frontier_31555_alt_31643_nnz_count_31647_local_38464, glam_args)
                        __frontier_31555_use_dense_31754 = glam_release!(__frontier_31555_use_dense_31754, glam_args)
                        _short_circuit_38377 = glam_release!(_short_circuit_38377, glam_args)
                        ___frontier_31555_alt_31643_stored_31765 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
                        ___frontier_31555_alt_31643_stored_31766 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
                        ___frontier_31555_alt_31643_size_31767 = glam_size(__frontier_31555_alt_31643, 0)
                        ___frontier_31555_alt_31643_size_31768 = glam_size(__frontier_31555_alt_31643, 1)
                        __frontier_31555_use_dense_31754 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_31555_to_sparse_31769 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_to_sparse_31769, __frontier_31555_use_dense_31754, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d785495acb0548e8a1ed75ae15c4bd0d(___frontier_31555_alt_31643_stored_31765, ___frontier_31555_alt_31643_stored_31766, ___frontier_31555_alt_31643_size_31767, ___frontier_31555_alt_31643_size_31768, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_use_dense_31754, __frontier_31555_to_sparse_31769)
                        ___frontier_31555_alt_31643_size_31767 = glam_release!(___frontier_31555_alt_31643_size_31767, glam_args)
                        ___frontier_31555_alt_31643_size_31768 = glam_release!(___frontier_31555_alt_31643_size_31768, glam_args)
                        ___frontier_31555_alt_31643_stored_31765 = glam_release!(___frontier_31555_alt_31643_stored_31765, glam_args)
                        ___frontier_31555_alt_31643_stored_31766 = glam_release!(___frontier_31555_alt_31643_stored_31766, glam_args)
                        if __frontier_31555_to_sparse_31769[]
                            __frontier_31555_to_sparse_31769 = glam_release!(__frontier_31555_to_sparse_31769, glam_args)
                            _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                            _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31754, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fcf8ddd8be6444a5b5c13480cd15273e(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_use_dense_31754, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_31555, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                        else
                            __frontier_31555_to_sparse_31769 = glam_release!(__frontier_31555_to_sparse_31769, glam_args)
                        end
                    else
                        _frontier_31555 = glam_release!(_frontier_31555, glam_args)
                        _frontier_31555 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_31566, 0), ))
                        _short_circuit_38467 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31754, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_57106cc6373947b2943c310eccbb6043(frontier, _G_T_31566, _unvisited_alt_31595, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_use_dense_31754, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_31555, _short_circuit_38467, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_31566, 0))
                        _short_circuit_38467 = glam_release!(_short_circuit_38467, glam_args)
                    end
                    __frontier_31555_in_dense_31646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b587529a5e524ca5aacb0e9857d85e2e(__frontier_31555_use_dense_31754, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_31555_in_dense_31646)
                    __frontier_31555_use_dense_31754 = glam_release!(__frontier_31555_use_dense_31754, glam_args)
                end
            end
        end
        __frontier_alt_31579_size_31585 = glam_size(_frontier_alt_31579, 0)
        __frontier_alt_31579_size_31586 = glam_size(_frontier_alt_31579, 1)
        if __frontier_31555_in_dense_31646[]
            __frontier_31555_stored_31587 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 0)
            __frontier_31555_stored_31588 = glam_nnz(__frontier_31555_alt_31643, ___frontier_31555_alt_31643_nnz_count_31647, 1)
            _frontier_est_31589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_31584 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_62f8f7d1a83f41ed92c3e87507241180(__frontier_31555_stored_31587, __frontier_31555_stored_31588, __frontier_alt_31579_size_31585, __frontier_alt_31579_size_31586, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_31589, _frontier_use_dense_31584)
            __frontier_31555_stored_31587 = glam_release!(__frontier_31555_stored_31587, glam_args)
            __frontier_31555_stored_31588 = glam_release!(__frontier_31555_stored_31588, glam_args)
            __frontier_alt_31579_size_31585 = glam_release!(__frontier_alt_31579_size_31585, glam_args)
            __frontier_alt_31579_size_31586 = glam_release!(__frontier_alt_31579_size_31586, glam_args)
            _frontier_est_31589 = glam_release!(_frontier_est_31589, glam_args)
            if _frontier_use_dense_31584[]
                __frontier_alt_31579_nnz_count_31583 = glam_release!(__frontier_alt_31579_nnz_count_31583, glam_args)
                _frontier_alt_31579 = glam_release!(_frontier_alt_31579, glam_args)
                _frontier_alt_31579 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                __frontier_alt_31579_nnz_count_31583 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_31579_nnz_count_31583_local_39074 = Finch.Scalar{0, Int64}(0)
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_31579_nnz_count_31583, ) = kernel_a0be1bc470d64608a1873e65b4fadca1(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, ___frontier_alt_31579_nnz_count_31583_local_39074, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                ___frontier_alt_31579_nnz_count_31583_local_39074 = glam_release!(___frontier_alt_31579_nnz_count_31583_local_39074, glam_args)
                _frontier_use_dense_31584 = glam_release!(_frontier_use_dense_31584, glam_args)
                __frontier_alt_31579_stored_31590 = glam_nnz(_frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, 0)
                __frontier_alt_31579_stored_31591 = glam_nnz(_frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, 1)
                __frontier_alt_31579_size_31592 = glam_size(_frontier_alt_31579, 0)
                __frontier_alt_31579_size_31593 = glam_size(_frontier_alt_31579, 1)
                _frontier_use_dense_31584 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_31594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_to_sparse_31594, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_80a7191d3a2e4bf9a7d157e3504bbbf1(__frontier_alt_31579_stored_31590, __frontier_alt_31579_stored_31591, __frontier_alt_31579_size_31592, __frontier_alt_31579_size_31593, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_31584, _frontier_to_sparse_31594)
                __frontier_alt_31579_size_31592 = glam_release!(__frontier_alt_31579_size_31592, glam_args)
                __frontier_alt_31579_size_31593 = glam_release!(__frontier_alt_31579_size_31593, glam_args)
                __frontier_alt_31579_stored_31590 = glam_release!(__frontier_alt_31579_stored_31590, glam_args)
                __frontier_alt_31579_stored_31591 = glam_release!(__frontier_alt_31579_stored_31591, glam_args)
                if _frontier_to_sparse_31594[]
                    _frontier_to_sparse_31594 = glam_release!(_frontier_to_sparse_31594, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f34bb2b6612c466e94d9c61c239aed46(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
                else
                    _frontier_to_sparse_31594 = glam_release!(_frontier_to_sparse_31594, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1), ))
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f34bb2b6612c466e94d9c61c239aed46(__frontier_31555_alt_31643, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_31555_alt_31643, 0), finch_size(__frontier_31555_alt_31643, 1))
            end
        else
            __frontier_31555_stored_31587 = glam_dimension_size(_frontier_31555, 0)
            __frontier_31555_stored_31588 = glam_dimension_size(_frontier_31555, 1)
            _frontier_est_31589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_31584 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_62f8f7d1a83f41ed92c3e87507241180(__frontier_31555_stored_31587, __frontier_31555_stored_31588, __frontier_alt_31579_size_31585, __frontier_alt_31579_size_31586, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_31589, _frontier_use_dense_31584)
            __frontier_31555_stored_31587 = glam_release!(__frontier_31555_stored_31587, glam_args)
            __frontier_31555_stored_31588 = glam_release!(__frontier_31555_stored_31588, glam_args)
            __frontier_alt_31579_size_31585 = glam_release!(__frontier_alt_31579_size_31585, glam_args)
            __frontier_alt_31579_size_31586 = glam_release!(__frontier_alt_31579_size_31586, glam_args)
            _frontier_est_31589 = glam_release!(_frontier_est_31589, glam_args)
            if _frontier_use_dense_31584[]
                __frontier_alt_31579_nnz_count_31583 = glam_release!(__frontier_alt_31579_nnz_count_31583, glam_args)
                _frontier_alt_31579 = glam_release!(_frontier_alt_31579, glam_args)
                _frontier_alt_31579 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_31555, 0), finch_size(_frontier_31555, 1), ))
                __frontier_alt_31579_nnz_count_31583 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_31579_nnz_count_31583_local_39518 = Finch.Scalar{0, Int64}(0)
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_31579_nnz_count_31583, ) = kernel_75c7bb2098a24cda95869d802ec1eaf2(_frontier_31555, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, ___frontier_alt_31579_nnz_count_31583_local_39518, finch_size(_frontier_31555, 0), finch_size(_frontier_31555, 1))
                ___frontier_alt_31579_nnz_count_31583_local_39518 = glam_release!(___frontier_alt_31579_nnz_count_31583_local_39518, glam_args)
                _frontier_use_dense_31584 = glam_release!(_frontier_use_dense_31584, glam_args)
                __frontier_alt_31579_stored_31590 = glam_nnz(_frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, 0)
                __frontier_alt_31579_stored_31591 = glam_nnz(_frontier_alt_31579, __frontier_alt_31579_nnz_count_31583, 1)
                __frontier_alt_31579_size_31592 = glam_size(_frontier_alt_31579, 0)
                __frontier_alt_31579_size_31593 = glam_size(_frontier_alt_31579, 1)
                _frontier_use_dense_31584 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_31594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_to_sparse_31594, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_80a7191d3a2e4bf9a7d157e3504bbbf1(__frontier_alt_31579_stored_31590, __frontier_alt_31579_stored_31591, __frontier_alt_31579_size_31592, __frontier_alt_31579_size_31593, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_31584, _frontier_to_sparse_31594)
                __frontier_alt_31579_size_31592 = glam_release!(__frontier_alt_31579_size_31592, glam_args)
                __frontier_alt_31579_size_31593 = glam_release!(__frontier_alt_31579_size_31593, glam_args)
                __frontier_alt_31579_stored_31590 = glam_release!(__frontier_alt_31579_stored_31590, glam_args)
                __frontier_alt_31579_stored_31591 = glam_release!(__frontier_alt_31579_stored_31591, glam_args)
                if _frontier_to_sparse_31594[]
                    _frontier_to_sparse_31594 = glam_release!(_frontier_to_sparse_31594, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1), ))
                    (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8230f45434194acdbe89a701e7d37f64(_frontier_alt_31579, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1))
                else
                    _frontier_to_sparse_31594 = glam_release!(_frontier_to_sparse_31594, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_31555, 0), finch_size(_frontier_31555, 1), ))
                (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6f754e322cf440848c04693b83756f60(_frontier_31555, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_alt_31579, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_31555, 0), finch_size(_frontier_31555, 1))
            end
        end
        _frontier_in_dense_31582 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _frontier_use_dense_31584, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b205d17700dc4bb9a214ff96b3b051e5(_frontier_use_dense_31584, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_31582)
        if _frontier_use_dense_31584[]
            _frontier_use_dense_31584 = glam_release!(_frontier_use_dense_31584, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_39871 = Finch.Scalar{false, Bool}(false)
            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_1bf6d4e0cdcd41f7be5f7a2d0dee4be1(_frontier_alt_31579, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_39871, finch_size(_frontier_alt_31579, 0), finch_size(_frontier_alt_31579, 1))
            _nonempty_local_39871 = glam_release!(_nonempty_local_39871, glam_args)
        else
            _frontier_use_dense_31584 = glam_release!(_frontier_use_dense_31584, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_39961 = Finch.Scalar{false, Bool}(false)
            (__G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_ab9a0d24a8904b2194509ad036d84e93(frontier, __G_T_31566_stored_31574, __G_T_31566_stored_31671, __G_T_31566_stored_31701, __G_T_31566_stored_31731, __G_T_31566_stored_31762, __frontier_31555_alt_31643, __frontier_31555_in_dense_31646, _G_T_31566, _G_stored_31571, _G_stored_31655, _G_stored_31685, _G_stored_31715, _G_stored_31746, _frontier_31555, _frontier_alt_31579, _frontier_in_dense_31582, _unvisited_alt_31595, _unvisited_in_dense_31598, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_39961, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_39961 = glam_release!(_nonempty_local_39961, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_31555_alt_31643_nnz_count_31647 = glam_release!(___frontier_31555_alt_31643_nnz_count_31647, glam_args)
    __G_T_31566_stored_31574 = glam_release!(__G_T_31566_stored_31574, glam_args)
    __G_T_31566_stored_31671 = glam_release!(__G_T_31566_stored_31671, glam_args)
    __G_T_31566_stored_31701 = glam_release!(__G_T_31566_stored_31701, glam_args)
    __G_T_31566_stored_31731 = glam_release!(__G_T_31566_stored_31731, glam_args)
    __G_T_31566_stored_31762 = glam_release!(__G_T_31566_stored_31762, glam_args)
    __frontier_31555_alt_31643 = glam_release!(__frontier_31555_alt_31643, glam_args)
    __frontier_alt_31579_nnz_count_31583 = glam_release!(__frontier_alt_31579_nnz_count_31583, glam_args)
    _G_T_31566 = glam_release!(_G_T_31566, glam_args)
    _G_stored_31571 = glam_release!(_G_stored_31571, glam_args)
    _G_stored_31655 = glam_release!(_G_stored_31655, glam_args)
    _G_stored_31685 = glam_release!(_G_stored_31685, glam_args)
    _G_stored_31715 = glam_release!(_G_stored_31715, glam_args)
    _G_stored_31746 = glam_release!(_G_stored_31746, glam_args)
    _frontier_31555 = glam_release!(_frontier_31555, glam_args)
    _frontier_alt_31579 = glam_release!(_frontier_alt_31579, glam_args)
    _unvisited_alt_31595 = glam_release!(_unvisited_alt_31595, glam_args)
    _unvisited_nnz_count_31599 = glam_release!(_unvisited_nnz_count_31599, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_31582[]
        _frontier_in_dense_31582 = glam_release!(_frontier_in_dense_31582, glam_args)
    else
        _frontier_in_dense_31582 = glam_release!(_frontier_in_dense_31582, glam_args)
    end
    _unvisited_in_alt_31642 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_31555_in_dense_31646, _unvisited_in_alt_31642, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2efa6646b159426696f81cdb0125597f(_unvisited_in_dense_31598, __frontier_31555_in_dense_31646, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_31642)
    _unvisited_in_dense_31598 = glam_release!(_unvisited_in_dense_31598, glam_args)
    if _unvisited_in_alt_31642[]
        _unvisited_in_alt_31642 = glam_release!(_unvisited_in_alt_31642, glam_args)
    else
        _unvisited_in_alt_31642 = glam_release!(_unvisited_in_alt_31642, glam_args)
    end
    if __frontier_31555_in_dense_31646[]
        __frontier_31555_in_dense_31646 = glam_release!(__frontier_31555_in_dense_31646, glam_args)
    else
        __frontier_31555_in_dense_31646 = glam_release!(__frontier_31555_in_dense_31646, glam_args)
    end
    _condition_31563 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_31563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1001c98b76194c9cb122857b8576f59c(bc_update, d, G, H, W, nS0, paths, upd, _condition_31563, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_31771 = glam_size(W, 0)
    _init_arg_31772 = glam_size(W, 1)
    _W_alt_31770 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_31771[]) * Int(_init_arg_31772[]))), Int(_init_arg_31772[])), Int(_init_arg_31771[])))
    _init_arg_31771 = glam_release!(_init_arg_31771, glam_args)
    _init_arg_31772 = glam_release!(_init_arg_31772, glam_args)
    __W_alt_31770_nnz_count_31774 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_31770_nnz_count_31774 = glam_release!(__W_alt_31770_nnz_count_31774, glam_args)
    _W_in_dense_31773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_31770, _W_in_dense_31773, _condition_31563, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1be98e50ac8b4a87b6a1cb2e9d34dc73(_W_alt_31770, _condition_31563, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_31773)
    _init_arg_31787 = glam_size(upd, 0)
    _init_arg_31788 = glam_size(upd, 1)
    _upd_alt_31786 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_31787[]) * Int(_init_arg_31788[]))), Int(_init_arg_31788[])), Int(_init_arg_31787[])))
    _init_arg_31787 = glam_release!(_init_arg_31787, glam_args)
    _init_arg_31788 = glam_release!(_init_arg_31788, glam_args)
    __upd_alt_31786_nnz_count_31790 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_31786_nnz_count_31790 = glam_release!(__upd_alt_31786_nnz_count_31790, glam_args)
    _upd_in_dense_31789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_31770, _W_in_dense_31773, _condition_31563, _upd_alt_31786, _upd_in_dense_31789, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f7bfa3face624c068a40eb76e07e7ee0(_W_alt_31770, _W_in_dense_31773, _condition_31563, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_31789)
    while _condition_31563[]
        _condition_31563 = glam_release!(_condition_31563, glam_args)
        _H_size_31550 = glam_size(H, 1)
        _W_in_dense_31773 = glam_release!(_W_in_dense_31773, glam_args)
        _upd_in_dense_31789 = glam_release!(_upd_in_dense_31789, glam_args)
        _H_size_31551 = glam_size(H, 2)
        _H_slice_31549 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_31551[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_31550[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_31550[])))
        _init_arg_31564 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_31564_local_40161 = Finch.Scalar{0, Int64}(0)
        (_H_size_31550, _H_size_31551, _H_slice_31549, _W_alt_31770, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bde62a78767b4789b773b24871495dcd(d, _H_slice_31549, H, _H_size_31550, _H_size_31551, _W_alt_31770, _upd_alt_31786, G, W, bc_update, nS0, paths, upd, _init_arg_31564, __init_arg_31564_local_40161, finch_size(H, 1), finch_size(H, 2))
        __init_arg_31564_local_40161 = glam_release!(__init_arg_31564_local_40161, glam_args)
        _init_arg_31564 = glam_release!(_init_arg_31564, glam_args)
        __W_alt_31770_size_31776 = glam_size(_W_alt_31770, 0)
        __W_alt_31770_size_31777 = glam_size(_W_alt_31770, 1)
        __H_slice_31549_stored_31778 = glam_dimension_size(_H_slice_31549, 0)
        __H_slice_31549_stored_31779 = glam_dimension_size(_H_slice_31549, 1)
        _W_est_31780 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_31775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_31550, _H_size_31551, _H_slice_31549, _W_alt_31770, _W_use_dense_31775, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f802556c00bd451391c5b8b1c011bf59(__H_slice_31549_stored_31778, __H_slice_31549_stored_31779, __W_alt_31770_size_31776, __W_alt_31770_size_31777, _H_size_31550, _H_size_31551, _H_slice_31549, _W_alt_31770, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _W_est_31780, _W_use_dense_31775)
        __H_slice_31549_stored_31778 = glam_release!(__H_slice_31549_stored_31778, glam_args)
        __H_slice_31549_stored_31779 = glam_release!(__H_slice_31549_stored_31779, glam_args)
        __W_alt_31770_size_31776 = glam_release!(__W_alt_31770_size_31776, glam_args)
        __W_alt_31770_size_31777 = glam_release!(__W_alt_31770_size_31777, glam_args)
        _W_est_31780 = glam_release!(_W_est_31780, glam_args)
        if _W_use_dense_31775[]
            _W_alt_31770 = glam_release!(_W_alt_31770, glam_args)
            _W_alt_31770 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_31549, 0), finch_size(_H_slice_31549, 1), ))
            __W_alt_31770_nnz_count_31774 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_31770_nnz_count_31774_local_40270 = Finch.Scalar{0, Int64}(0)
            (_H_size_31550, _H_size_31551, _W_alt_31770, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_31770_nnz_count_31774, ) = kernel_8a9a3c60086d44c89b080f550705ef04(_H_slice_31549, bc_update, paths, _H_size_31550, _H_size_31551, _upd_alt_31786, G, H, W, d, nS0, upd, _W_alt_31770, __W_alt_31770_nnz_count_31774, ___W_alt_31770_nnz_count_31774_local_40270, finch_size(_H_slice_31549, 0), finch_size(_H_slice_31549, 1))
            ___W_alt_31770_nnz_count_31774_local_40270 = glam_release!(___W_alt_31770_nnz_count_31774_local_40270, glam_args)
            _H_slice_31549 = glam_release!(_H_slice_31549, glam_args)
            _W_use_dense_31775 = glam_release!(_W_use_dense_31775, glam_args)
            __W_alt_31770_stored_31781 = glam_nnz(_W_alt_31770, __W_alt_31770_nnz_count_31774, 0)
            __W_alt_31770_stored_31782 = glam_nnz(_W_alt_31770, __W_alt_31770_nnz_count_31774, 1)
            __W_alt_31770_nnz_count_31774 = glam_release!(__W_alt_31770_nnz_count_31774, glam_args)
            __W_alt_31770_size_31783 = glam_size(_W_alt_31770, 0)
            __W_alt_31770_size_31784 = glam_size(_W_alt_31770, 1)
            _W_use_dense_31775 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_31785 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_31550, _H_size_31551, _W_alt_31770, _W_to_sparse_31785, _W_use_dense_31775, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ced3c085bb47408f9af654f3729c04a2(__W_alt_31770_stored_31781, __W_alt_31770_stored_31782, __W_alt_31770_size_31783, __W_alt_31770_size_31784, _H_size_31550, _H_size_31551, _W_alt_31770, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_31775, _W_to_sparse_31785)
            __W_alt_31770_size_31783 = glam_release!(__W_alt_31770_size_31783, glam_args)
            __W_alt_31770_size_31784 = glam_release!(__W_alt_31770_size_31784, glam_args)
            __W_alt_31770_stored_31781 = glam_release!(__W_alt_31770_stored_31781, glam_args)
            __W_alt_31770_stored_31782 = glam_release!(__W_alt_31770_stored_31782, glam_args)
            if _W_to_sparse_31785[]
                _W_to_sparse_31785 = glam_release!(_W_to_sparse_31785, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_31770, 0), finch_size(_W_alt_31770, 1), ))
                (_H_size_31550, _H_size_31551, _W_alt_31770, _W_use_dense_31775, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_021a6591398e40e084681934b8fdda20(_W_alt_31770, _H_size_31550, _H_size_31551, _W_use_dense_31775, _upd_alt_31786, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_31770, 0), finch_size(_W_alt_31770, 1))
            else
                _W_to_sparse_31785 = glam_release!(_W_to_sparse_31785, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_31549, 0), finch_size(_H_slice_31549, 1), ))
            (_H_size_31550, _H_size_31551, _W_alt_31770, _W_use_dense_31775, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9ce72cbae5c9473db37572ac29d388fd(_H_slice_31549, bc_update, paths, _H_size_31550, _H_size_31551, _W_alt_31770, _W_use_dense_31775, _upd_alt_31786, G, H, d, nS0, upd, W, finch_size(_H_slice_31549, 0), finch_size(_H_slice_31549, 1))
            _H_slice_31549 = glam_release!(_H_slice_31549, glam_args)
        end
        _W_in_dense_31773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_31550, _H_size_31551, _W_alt_31770, _W_in_dense_31773, _W_use_dense_31775, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_95d56446dcce44bd9d2b3a8d5d8ddf54(_W_use_dense_31775, _H_size_31550, _H_size_31551, _W_alt_31770, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_31773)
        _H_slice_31552 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_31551[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_31550[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_31550[])))
        _H_size_31550 = glam_release!(_H_size_31550, glam_args)
        _H_size_31551 = glam_release!(_H_size_31551, glam_args)
        _init_arg_31565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_31565_local_40514 = Finch.Scalar{0, Int64}(0)
        (_H_slice_31552, _W_alt_31770, _W_in_dense_31773, _W_use_dense_31775, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e5a716639aa540c6bf975b5fd1806f36(d, _H_slice_31552, H, _W_alt_31770, _W_in_dense_31773, _W_use_dense_31775, _upd_alt_31786, G, W, bc_update, nS0, paths, upd, _init_arg_31565, __init_arg_31565_local_40514, finch_size(H, 1), finch_size(H, 2))
        __init_arg_31565_local_40514 = glam_release!(__init_arg_31565_local_40514, glam_args)
        _init_arg_31565 = glam_release!(_init_arg_31565, glam_args)
        if _W_use_dense_31775[]
            _W_use_dense_31775 = glam_release!(_W_use_dense_31775, glam_args)
            __upd_alt_31786_size_31792 = glam_size(_upd_alt_31786, 0)
            __upd_alt_31786_size_31793 = glam_size(_upd_alt_31786, 1)
            __H_slice_31552_stored_31794 = glam_dimension_size(_H_slice_31552, 0)
            __H_slice_31552_stored_31795 = glam_dimension_size(_H_slice_31552, 1)
            _upd_est_31796 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_31791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_31552, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_use_dense_31791, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ecaa25a7390e4a0a8dfee420e287b5f6(__H_slice_31552_stored_31794, __H_slice_31552_stored_31795, __upd_alt_31786_size_31792, __upd_alt_31786_size_31793, _H_slice_31552, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_31796, _upd_use_dense_31791)
            __H_slice_31552_stored_31794 = glam_release!(__H_slice_31552_stored_31794, glam_args)
            __H_slice_31552_stored_31795 = glam_release!(__H_slice_31552_stored_31795, glam_args)
            __upd_alt_31786_size_31792 = glam_release!(__upd_alt_31786_size_31792, glam_args)
            __upd_alt_31786_size_31793 = glam_release!(__upd_alt_31786_size_31793, glam_args)
            _upd_est_31796 = glam_release!(_upd_est_31796, glam_args)
            if _upd_use_dense_31791[]
                _upd_alt_31786 = glam_release!(_upd_alt_31786, glam_args)
                _upd_alt_31786 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_31552, 0), finch_size(_H_slice_31552, 1), ))
                __upd_alt_31786_nnz_count_31790 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_31786_nnz_count_31790_local_40622 = Finch.Scalar{0, Int64}(0)
                (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_31786_nnz_count_31790, ) = kernel_8ab2d136b3db4703bbfa1fff3987d4d2(_H_slice_31552, G, _W_alt_31770, _W_in_dense_31773, H, W, bc_update, d, nS0, paths, upd, _upd_alt_31786, __upd_alt_31786_nnz_count_31790, ___upd_alt_31786_nnz_count_31790_local_40622, finch_size(_H_slice_31552, 0), finch_size(_H_slice_31552, 1), finch_size(G, 1))
                ___upd_alt_31786_nnz_count_31790_local_40622 = glam_release!(___upd_alt_31786_nnz_count_31790_local_40622, glam_args)
                _H_slice_31552 = glam_release!(_H_slice_31552, glam_args)
                _upd_use_dense_31791 = glam_release!(_upd_use_dense_31791, glam_args)
                __upd_alt_31786_stored_31797 = glam_nnz(_upd_alt_31786, __upd_alt_31786_nnz_count_31790, 0)
                __upd_alt_31786_stored_31798 = glam_nnz(_upd_alt_31786, __upd_alt_31786_nnz_count_31790, 1)
                __upd_alt_31786_nnz_count_31790 = glam_release!(__upd_alt_31786_nnz_count_31790, glam_args)
                __upd_alt_31786_size_31799 = glam_size(_upd_alt_31786, 0)
                __upd_alt_31786_size_31800 = glam_size(_upd_alt_31786, 1)
                _upd_use_dense_31791 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_31801 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_to_sparse_31801, _upd_use_dense_31791, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_db2cd1d64da448f59c88550dca19b510(__upd_alt_31786_stored_31797, __upd_alt_31786_stored_31798, __upd_alt_31786_size_31799, __upd_alt_31786_size_31800, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_31791, _upd_to_sparse_31801)
                __upd_alt_31786_size_31799 = glam_release!(__upd_alt_31786_size_31799, glam_args)
                __upd_alt_31786_size_31800 = glam_release!(__upd_alt_31786_size_31800, glam_args)
                __upd_alt_31786_stored_31797 = glam_release!(__upd_alt_31786_stored_31797, glam_args)
                __upd_alt_31786_stored_31798 = glam_release!(__upd_alt_31786_stored_31798, glam_args)
                if _upd_to_sparse_31801[]
                    _upd_to_sparse_31801 = glam_release!(_upd_to_sparse_31801, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_31786, 0), finch_size(_upd_alt_31786, 1), ))
                    (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_use_dense_31791, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0c2d49ad18a64a91ae34da1cb29792d6(_upd_alt_31786, _W_alt_31770, _W_in_dense_31773, _upd_use_dense_31791, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_31786, 0), finch_size(_upd_alt_31786, 1))
                else
                    _upd_to_sparse_31801 = glam_release!(_upd_to_sparse_31801, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_31552, 0), finch_size(_H_slice_31552, 1), ))
                (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_use_dense_31791, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d7aea315a1fa4cb1a14ce5c6648bad58(_H_slice_31552, G, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_use_dense_31791, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_31552, 0), finch_size(_H_slice_31552, 1), finch_size(G, 1))
                _H_slice_31552 = glam_release!(_H_slice_31552, glam_args)
            end
            _upd_in_dense_31789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_in_dense_31789, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1ab7ce19417a42939f716621580c4f9d(_upd_use_dense_31791, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_31789)
            _upd_use_dense_31791 = glam_release!(_upd_use_dense_31791, glam_args)
        else
            _W_use_dense_31775 = glam_release!(_W_use_dense_31775, glam_args)
            __upd_alt_31786_size_31803 = glam_size(_upd_alt_31786, 0)
            __upd_alt_31786_size_31804 = glam_size(_upd_alt_31786, 1)
            __H_slice_31552_stored_31805 = glam_dimension_size(_H_slice_31552, 0)
            __H_slice_31552_stored_31806 = glam_dimension_size(_H_slice_31552, 1)
            _upd_est_31807 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_31802 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_31552, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_use_dense_31802, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ecaa25a7390e4a0a8dfee420e287b5f6(__H_slice_31552_stored_31805, __H_slice_31552_stored_31806, __upd_alt_31786_size_31803, __upd_alt_31786_size_31804, _H_slice_31552, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_31807, _upd_use_dense_31802)
            __H_slice_31552_stored_31805 = glam_release!(__H_slice_31552_stored_31805, glam_args)
            __H_slice_31552_stored_31806 = glam_release!(__H_slice_31552_stored_31806, glam_args)
            __upd_alt_31786_size_31803 = glam_release!(__upd_alt_31786_size_31803, glam_args)
            __upd_alt_31786_size_31804 = glam_release!(__upd_alt_31786_size_31804, glam_args)
            _upd_est_31807 = glam_release!(_upd_est_31807, glam_args)
            if _upd_use_dense_31802[]
                _upd_alt_31786 = glam_release!(_upd_alt_31786, glam_args)
                _upd_alt_31786 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_31552, 0), finch_size(_H_slice_31552, 1), ))
                __upd_alt_31786_nnz_count_31790 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_31786_nnz_count_31790_local_40915 = Finch.Scalar{0, Int64}(0)
                (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_31786_nnz_count_31790, ) = kernel_11a7050687374b6599b190bdba3cb08a(_H_slice_31552, G, W, _W_alt_31770, _W_in_dense_31773, H, bc_update, d, nS0, paths, upd, _upd_alt_31786, __upd_alt_31786_nnz_count_31790, ___upd_alt_31786_nnz_count_31790_local_40915, finch_size(_H_slice_31552, 0), finch_size(_H_slice_31552, 1), finch_size(G, 1))
                ___upd_alt_31786_nnz_count_31790_local_40915 = glam_release!(___upd_alt_31786_nnz_count_31790_local_40915, glam_args)
                _H_slice_31552 = glam_release!(_H_slice_31552, glam_args)
                _upd_use_dense_31802 = glam_release!(_upd_use_dense_31802, glam_args)
                __upd_alt_31786_stored_31808 = glam_nnz(_upd_alt_31786, __upd_alt_31786_nnz_count_31790, 0)
                __upd_alt_31786_stored_31809 = glam_nnz(_upd_alt_31786, __upd_alt_31786_nnz_count_31790, 1)
                __upd_alt_31786_nnz_count_31790 = glam_release!(__upd_alt_31786_nnz_count_31790, glam_args)
                __upd_alt_31786_size_31810 = glam_size(_upd_alt_31786, 0)
                __upd_alt_31786_size_31811 = glam_size(_upd_alt_31786, 1)
                _upd_use_dense_31802 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_31812 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_to_sparse_31812, _upd_use_dense_31802, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_db2cd1d64da448f59c88550dca19b510(__upd_alt_31786_stored_31808, __upd_alt_31786_stored_31809, __upd_alt_31786_size_31810, __upd_alt_31786_size_31811, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_31802, _upd_to_sparse_31812)
                __upd_alt_31786_size_31810 = glam_release!(__upd_alt_31786_size_31810, glam_args)
                __upd_alt_31786_size_31811 = glam_release!(__upd_alt_31786_size_31811, glam_args)
                __upd_alt_31786_stored_31808 = glam_release!(__upd_alt_31786_stored_31808, glam_args)
                __upd_alt_31786_stored_31809 = glam_release!(__upd_alt_31786_stored_31809, glam_args)
                if _upd_to_sparse_31812[]
                    _upd_to_sparse_31812 = glam_release!(_upd_to_sparse_31812, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_31786, 0), finch_size(_upd_alt_31786, 1), ))
                    (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_use_dense_31802, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0c2d49ad18a64a91ae34da1cb29792d6(_upd_alt_31786, _W_alt_31770, _W_in_dense_31773, _upd_use_dense_31802, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_31786, 0), finch_size(_upd_alt_31786, 1))
                else
                    _upd_to_sparse_31812 = glam_release!(_upd_to_sparse_31812, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_31552, 0), finch_size(_H_slice_31552, 1), ))
                (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_use_dense_31802, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bce629cdcaed4bf393a82f25d1f528ef(_H_slice_31552, G, W, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_use_dense_31802, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_31552, 0), finch_size(_H_slice_31552, 1), finch_size(G, 1))
                _H_slice_31552 = glam_release!(_H_slice_31552, glam_args)
            end
            _upd_in_dense_31789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_in_dense_31789, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1ab7ce19417a42939f716621580c4f9d(_upd_use_dense_31802, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_31789)
            _upd_use_dense_31802 = glam_release!(_upd_use_dense_31802, glam_args)
        end
        if _upd_in_dense_31789[]
            (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_in_dense_31789, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9bf9bf524bfd49ddaf5a5afe3fd12d40(bc_update, _upd_alt_31786, paths, _W_alt_31770, _W_in_dense_31773, _upd_in_dense_31789, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_in_dense_31789, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_78ac94c285af4edb99c5a2ab21a0e51e(bc_update, upd, paths, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_in_dense_31789, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_31560 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_31563 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_31770, _W_in_dense_31773, _condition_31563, _upd_alt_31786, _upd_in_dense_31789, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6bd5a287a9fa451db18c1f71928956ff(d, _W_alt_31770, _W_in_dense_31773, _upd_alt_31786, _upd_in_dense_31789, G, H, W, bc_update, nS0, paths, upd, _d_31560, _condition_31563)
    end
    _condition_31563 = glam_release!(_condition_31563, glam_args)
    _W_alt_31770 = glam_release!(_W_alt_31770, glam_args)
    _upd_alt_31786 = glam_release!(_upd_alt_31786, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_31773[]
        _W_in_dense_31773 = glam_release!(_W_in_dense_31773, glam_args)
    else
        _W_in_dense_31773 = glam_release!(_W_in_dense_31773, glam_args)
    end
    if _upd_in_dense_31789[]
        _upd_in_dense_31789 = glam_release!(_upd_in_dense_31789, glam_args)
    else
        _upd_in_dense_31789 = glam_release!(_upd_in_dense_31789, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_31558 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_41249 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_77795358fc404b86a4e28bb1c566a8c6(bc_update, nS0, centrality, _centrality_31558, _nS0_local_41249, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_41249 = glam_release!(_nS0_local_41249, glam_args)
    bc_update = glam_release!(bc_update, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    return (centrality, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = betweenness(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
