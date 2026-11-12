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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#24472 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#24472_local#24733 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#24472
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
    Finch.@finch_kernel function kernel_e6edb358e68f49bb8f55443fecab7eef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, #G_T#24440, #G_stored#24444, #G_stored#24445, #frontier#24429, #frontier_alt#24452, #frontier_in_dense#24455, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_1cb53f661aa44769b4a32c9430d8a58d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := false
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 2
# arguments: ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, #G_T#24440, #G_stored#24444, #G_stored#24445, #frontier#24429, #frontier_alt#24452, #frontier_in_dense#24455, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_6917d1938480478db4b12a20a1229379(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 3
# arguments: ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #frontier#24429, #frontier_alt#24452, #frontier_in_dense#24455, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cb14761717684228a1a503df192b3df9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := false
        return v0,v1,v2,v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_in_dense#24455, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_a67a07b64c2749229a0f6415e5c76504(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v0,v32,v33,v34,v35,v36
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24436 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#24436_local#25143 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Scalar{0, Int64}(0)
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_1ae8f84c97b44919bf401fab6c0b9053(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        v37 .= 0
        v37[] := v36[]
        for v65 = 1:v38
            for v66 = 1:v39
                v0[v66,v65] += v1[v66,v65]
            end
        end
        v37[] := (v2[] - 1)
        for v67 = 1:v38
            for v68 = 1:v39
                let v69 = v1[v68,v67]
                    if !isequal((v69 > 0.0),false)
                        v3[v68,v67,identity(v37[] + 1)] <<Finch.initwrite(false)>>= (v69 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v1,v27,v28,v29,v3,v30,v31,v2,v32,v33,v0,v34,v35
    end
end)

# block kernel 6
# arguments: #unvisited_stored#24476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24477 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24474 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24475 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v39 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v40 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9f11b79b1c0f4a46b5ad8422a6aba1e6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v39[] := min((v0[] * v1[]),(v2[] * v3[]))
        v40[] := (v39[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v40,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#24472 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#25464 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#25464_local#25570 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#24472
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Scalar{0, Int64}(0)
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_3ebc393bcab44e5f878e69b8667900d8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        v37 .= 0
        for v65 = 1:v38
            for v66 = 1:v39
                v37[] += Finch.and(v0[v66,v65],!(isequal(v1[v66,v65],0.0)))
            end
        end
        v35[] += -(v37[])
        for v67 = 1:v38
            for v68 = 1:v39
                v0[v68,v67] &= isequal(v1[v68,v67],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v25,v26,v27,v28,v29,v30,v31,v32,v33,v0,v34,v35
    end
end)

# block kernel 8
# arguments: #unvisited_stored#24479 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24481 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24482 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24483 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_to_sparse#24483, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v39 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v40 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a11b773080b14ae1bd5f9ccfa21b80fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v39[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v40 .= false
        v40[] <<Finch.initwrite(false)>>= !(v39[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v40,v39,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_1bd6a9aadd454c7db589430d4687fc8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v35 .= false
        for v63 = 1:v36
            for v64 = 1:v37
                let v65 = v0[v64,v63]
                    if !isequal(v65,false)
                        v35[v64,v63] <<Finch.initwrite(false)>>= v65
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v35,v25,v26,v27,v28,v29,v30,v31,v32,v33,v0,v34
    end
end)

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_bc4ecd1f2855491f99aaa968796bf755(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v35 .= false
        for v63 = 1:v36
            for v64 = 1:v37
                let v65 = v1[v64,v63]
                    let v66 = v0[v64,v63]
                        if !isequal(Finch.and(v66,isequal(v65,0.0)),false)
                            v35[v64,v63] <<Finch.initwrite(false)>>= Finch.and(v66,isequal(v65,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v35,v25,v26,v27,v28,v29,v30,v31,v32,v33,v0,v34
    end
end)

# block kernel 11
# arguments: ##unvisited_alt#24468_stored#24486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24484 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24485 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9f11b79b1c0f4a46b5ad8422a6aba1e6

# block kernel 12
# arguments: #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#24472 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#24472_local#26094 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#24472
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v36 = Finch.Scalar{0, Int64}(0)
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_d099bf6d468a41afb191416008229f9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v34 .= false
        v36 .= 0
        for v64 = 1:v37
            for v65 = 1:v38
                let v66 = v1[v65,v64]
                    let v67 = v0[v65,v64]
                        v34[v65,v64] <<Finch.initwrite(false)>>= Finch.and(v67,isequal(v66,0.0))
                        v36[] += !isequal(Finch.and(v67,isequal(v66,0.0)),false)
                    end
                end
            end
        end
        v35 .= 0
        v35[] := v36[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v0,v25,v26,v27,v28,v29,v30,v31,v32,v34,v33,v35
    end
end)

# block kernel 13
# arguments: #unvisited_stored#24489 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24491 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24492 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_to_sparse#24493, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a11b773080b14ae1bd5f9ccfa21b80fd

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1bd6a9aadd454c7db589430d4687fc8c

# block kernel 15
# arguments: #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_068e0c1497504fb6817c47f0c0946c11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        for v63 = 1:v36
            for v64 = 1:v37
                v0[v64,v63] &= isequal(v1[v64,v63],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v0,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#24473 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, #unvisited_use_dense#24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ea35777206ee42f380afef8a890c32e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v36,v0,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 17
# arguments: #frontier_stored#24441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#24449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #push_pull_condition#24451, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v40 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v41 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v42 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3ad1951bff924341a9020adb91c3692c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v40[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v41[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(v2[],v7[]),1))
        v42[] := (v40[] <= v41[])
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v42,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39
    end
end)

# block kernel 18
# arguments: ##frontier_alt#24452_stored#24524 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24525 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_stored#24526 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24522 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24523 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_est#24530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24521, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v41 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v42 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_623a0a1d3b974e46aa4c9501f9ac1dfa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v43,v19,v20,v21,v3,v4,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 19
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24429_alt#24516_nnz_count#24520 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#24429_alt#24516_nnz_count#24520_local#26742 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24429_alt#24516_nnz_count#24520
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Scalar{0, Int64}(0)
        v38 = 1
        v39 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_a8aa70f131114fcba96cd9a22489a950(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
        v35 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v39
                let v67 = v0[v66,v65]
                    if !isequal(v67,0.0)
                        for v68 = 1:v41
                            v35[v68,v65] += ((v67 * v1[v68,v66]) * v2[v68,v65])
                        end
                    end
                end
            end
        end
        v37 .= 0
        for v69 = 1:v38
            for v70 = 1:v41
                v37[] += !isequal(v35[v70,v69],0.0)
            end
        end
        v36 .= 0
        v36[] := v37[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v35,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v25,v26,v1,v27,v28,v29,v30,v31,v32,v33,v2,v34,v36
    end
end)

# block kernel 20
# arguments: ###frontier#24429_alt#24516_stored#24531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_stored#24532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24533 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24534 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_to_sparse#24535 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_to_sparse#24535, ##frontier#24429_use_dense#24521, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v40 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v41 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_91d7211704e4477f9c695c88ac7ed46a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v40[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v41 .= false
        v41[] <<Finch.initwrite(false)>>= !(v40[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v41,v40,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39
    end
end)

# block kernel 21
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24521 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24521, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_73b8430ab53040b9b7360e4afd47ab9f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v36 .= 0.0
        for v64 = 1:v37
            for v65 = 1:v38
                let v66 = v0[v65,v64]
                    if !isequal(v66,0.0)
                        v36[v65,v64] <<Finch.initwrite(0.0)>>= v66
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v36,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 22
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24521 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24521, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = 1
        v38 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_61db163dfd5045ff95f1b7b72ed9e805(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v40)
        v36 .= 0.0
        for v64 = 1:v37
            for v65 = 1:v38
                let v66 = v0[v65,v64]
                    if !isequal(v66,0.0)
                        for v67 = 1:v40
                            let v68 = v2[v67,v64]
                                let v69 = v1[v67,v65]
                                    if !isequal(((v66 * v69) * v68),0.0)
                                        v36[v67,v64] += ((v66 * v69) * v68)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v36,v0,v26,v27,v1,v28,v29,v30,v31,v32,v33,v34,v2,v35
    end
end)

# block kernel 23
# arguments: ##frontier#24429_use_dense#24521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4349cd325b9f43238d5aa74e3ad36fbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v37,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36
    end
end)

# block kernel 24
# arguments: ##frontier_alt#24452_stored#24539 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_size#24543 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24537 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24538 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_est#24545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24536 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24536, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v41 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v42 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0021de27e8444d97b84105509ed50974(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v2,v5,v10,v11,v12,v13,v14,v15,v16,v43,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 25
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24429_alt#24516_nnz_count#24520 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#27281 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#24429_alt#24516_nnz_count#24520_local#27388 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24429_alt#24516_nnz_count#24520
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.ShortCircuitScalar{0.0, Float64}()
        v38 = Finch.Scalar{0, Int64}(0)
        v39 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_0b9ea4fbde8943bb9de7318515ca1bc7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v35 .= 0.0
        v38 .= 0
        for v66 = 1:v39
            for v67 = 1:v41
                let v68 = v2[v67,v66]
                    if !isequal(v68,false)
                        v37 .= 0.0
                        for v69 = 1:v40
                            v37[] += ((v0[v69,v66] * v1[v69,v67]) * v68)
                        end
                        v35[v67,v66] += v37[]
                        v38[] += !isequal(v37[],0.0)
                    end
                end
            end
        end
        v36 .= 0
        v36[] := v38[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v35,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v2,v34,v36
    end
end)

# block kernel 26
# arguments: ###frontier#24429_alt#24516_stored#24546 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_stored#24547 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24548 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24549 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_to_sparse#24550 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_to_sparse#24550, ##frontier#24429_use_dense#24536, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_91d7211704e4477f9c695c88ac7ed46a

# block kernel 27
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24536 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24536, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_73b8430ab53040b9b7360e4afd47ab9f

# block kernel 28
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24536 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#27391 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24536, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.ShortCircuitScalar{0.0, Float64}()
        v38 = 1
        v39 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_c23da258fb0e42d3996beee7fac35db5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v36 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v40
                let v67 = v2[v66,v65]
                    if !isequal(v67,false)
                        v37 .= 0.0
                        for v68 = 1:v39
                            v37[] += ((v0[v68,v65] * v1[v68,v66]) * v67)
                        end
                        if !isequal(v37[],0.0)
                            v36[v66,v65] += v37[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v36,v0,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v2,v35
    end
end)

# block kernel 29
# arguments: ##frontier#24429_use_dense#24536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4349cd325b9f43238d5aa74e3ad36fbe

# block kernel 30
# arguments: #frontier_stored#24441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#24449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #push_pull_condition#24451, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3ad1951bff924341a9020adb91c3692c

# block kernel 31
# arguments: ##frontier_alt#24452_stored#24554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24555 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_stored#24556 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24559 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24552 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24553 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_est#24560 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24551 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24551, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v41 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v42 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_47be8a06babf46daac631aa8f736d066(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v43,v19,v20,v21,v22,v23,v3,v4,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 32
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24429_alt#24516_nnz_count#24520 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#24429_alt#24516_nnz_count#24520_local#28149 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24429_alt#24516_nnz_count#24520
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Scalar{0, Int64}(0)
        v38 = 1
        v39 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_c60e99e0ef044ff19943be456a533ef2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
        v35 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v39
                let v67 = v0[v66,v65]
                    if !isequal(v67,0.0)
                        for v68 = 1:v41
                            v35[v68,v65] += ((v67 * v1[v68,v66]) * v2[Finch.follow(v68),v65])
                        end
                    end
                end
            end
        end
        v37 .= 0
        for v69 = 1:v38
            for v70 = 1:v41
                v37[] += !isequal(v35[v70,v69],0.0)
            end
        end
        v36 .= 0
        v36[] := v37[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v35,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v2,v25,v1,v26,v27,v28,v29,v30,v31,v32,v33,v34,v36
    end
end)

# block kernel 33
# arguments: ###frontier#24429_alt#24516_stored#24561 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_stored#24562 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24563 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24564 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24551 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_to_sparse#24565 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_to_sparse#24565, ##frontier#24429_use_dense#24551, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_91d7211704e4477f9c695c88ac7ed46a

# block kernel 34
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24551 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24551, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_73b8430ab53040b9b7360e4afd47ab9f

# block kernel 35
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24551 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24551, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = 1
        v38 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_f3486d7e54e4449191cb1afa00b7c5ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v40)
        v36 .= 0.0
        for v64 = 1:v37
            for v65 = 1:v38
                let v66 = v0[v65,v64]
                    if !isequal(v66,0.0)
                        for v67 = 1:v40
                            let v68 = v2[Finch.follow(v67),v64]
                                let v69 = v1[v67,v65]
                                    if !isequal(((v66 * v69) * v68),0.0)
                                        v36[v67,v64] += ((v66 * v69) * v68)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v36,v0,v2,v26,v1,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 36
# arguments: ##frontier#24429_use_dense#24551 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4349cd325b9f43238d5aa74e3ad36fbe

# block kernel 37
# arguments: ##frontier_alt#24452_stored#24569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24570 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24572 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_size#24573 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24567 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24568 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_est#24575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24566 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24566, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v41 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v42 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d4acecd40f8447aa821e8b81722996b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v2,v5,v12,v13,v14,v15,v16,v43,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 38
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24429_alt#24516_nnz_count#24520 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#28688 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#24429_alt#24516_nnz_count#24520_local#28795 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24429_alt#24516_nnz_count#24520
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.ShortCircuitScalar{0.0, Float64}()
        v38 = Finch.Scalar{0, Int64}(0)
        v39 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_3d6c68260fcb47988dd2034e8e38cb40(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v35 .= 0.0
        v38 .= 0
        for v66 = 1:v39
            for v67 = 1:v41
                let v68 = v2[v67,v66]
                    if !isequal(v68,false)
                        v37 .= 0.0
                        for v69 = 1:v40
                            v37[] += ((v0[v69,v66] * v1[v69,v67]) * v68)
                        end
                        v35[v67,v66] += v37[]
                        v38[] += !isequal(v37[],0.0)
                    end
                end
            end
        end
        v36 .= 0
        v36[] := v38[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v35,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v2,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v36
    end
end)

# block kernel 39
# arguments: ###frontier#24429_alt#24516_stored#24576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_stored#24577 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24578 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24579 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24566 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_to_sparse#24580 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_to_sparse#24580, ##frontier#24429_use_dense#24566, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_91d7211704e4477f9c695c88ac7ed46a

# block kernel 40
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24566 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24566, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_73b8430ab53040b9b7360e4afd47ab9f

# block kernel 41
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24566 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#28798 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24566, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.ShortCircuitScalar{0.0, Float64}()
        v38 = 1
        v39 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_0a8e633e69b449ff9d6a84c2afb7db37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v36 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v40
                let v67 = v2[v66,v65]
                    if !isequal(v67,false)
                        v37 .= 0.0
                        for v68 = 1:v39
                            v37[] += ((v0[v68,v65] * v1[v68,v66]) * v67)
                        end
                        if !isequal(v37[],0.0)
                            v36[v66,v65] += v37[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v36,v0,v2,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 42
# arguments: ##frontier#24429_use_dense#24566 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4349cd325b9f43238d5aa74e3ad36fbe

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24436 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#24436_local#25251 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Scalar{0, Int64}(0)
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_2d0f2e82ab324bc39458bce2a40f536a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        v37 .= 0
        v37[] := v36[]
        for v65 = 1:v38
            for v66 = 1:v39
                v0[v66,v65] += v1[v66,v65]
            end
        end
        v37[] := (v2[] - 1)
        for v67 = 1:v38
            for v68 = 1:v39
                let v69 = v1[v68,v67]
                    if !isequal((v69 > 0.0),false)
                        v3[v68,v67,identity(v37[] + 1)] <<Finch.initwrite(false)>>= (v69 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v3,v31,v32,v2,v1,v33,v0,v34,v35
    end
end)

# block kernel 44
# arguments: #unvisited_stored#24497 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24498 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24495 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24496 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24499 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9f11b79b1c0f4a46b5ad8422a6aba1e6

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#24472 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#29432 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#29432_local#29538 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#24472
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Scalar{0, Int64}(0)
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_daedf27730c54ad6a3cd8132a508f11f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        v37 .= 0
        for v65 = 1:v38
            for v66 = 1:v39
                v37[] += Finch.and(v0[v66,v65],!(isequal(v1[v66,v65],0.0)))
            end
        end
        v35[] += -(v37[])
        for v67 = 1:v38
            for v68 = 1:v39
                v0[v68,v67] &= isequal(v1[v68,v67],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v1,v32,v33,v0,v34,v35
    end
end)

# block kernel 46
# arguments: #unvisited_stored#24500 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24501 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24502 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24503 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_to_sparse#24504, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a11b773080b14ae1bd5f9ccfa21b80fd

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1bd6a9aadd454c7db589430d4687fc8c

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_9cd2458cf65f4d44911c13f6d6e54cbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v35 .= false
        for v63 = 1:v36
            for v64 = 1:v37
                let v65 = v1[v64,v63]
                    let v66 = v0[v64,v63]
                        if !isequal(Finch.and(v66,isequal(v65,0.0)),false)
                            v35[v64,v63] <<Finch.initwrite(false)>>= Finch.and(v66,isequal(v65,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v35,v26,v27,v28,v29,v30,v31,v1,v32,v33,v0,v34
    end
end)

# block kernel 49
# arguments: ##unvisited_alt#24468_stored#24507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24505 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24506 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#24509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_9f11b79b1c0f4a46b5ad8422a6aba1e6

# block kernel 50
# arguments: #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#24472 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#24472_local#30062 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#24472
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v36 = Finch.Scalar{0, Int64}(0)
        v37 = 1
        v38 = 1
    Finch.@finch_kernel function kernel_64a967802bb44a73ab2a7deb69c73ae1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v34 .= false
        v36 .= 0
        for v64 = 1:v37
            for v65 = 1:v38
                let v66 = v1[v65,v64]
                    let v67 = v0[v65,v64]
                        v34[v65,v64] <<Finch.initwrite(false)>>= Finch.and(v67,isequal(v66,0.0))
                        v36[] += !isequal(Finch.and(v67,isequal(v66,0.0)),false)
                    end
                end
            end
        end
        v35 .= 0
        v35[] := v36[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v0,v26,v27,v28,v29,v30,v1,v31,v32,v34,v33,v35
    end
end)

# block kernel 51
# arguments: #unvisited_stored#24510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24511 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#24512 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#24513 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#24514 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_to_sparse#24514, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a11b773080b14ae1bd5f9ccfa21b80fd

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1bd6a9aadd454c7db589430d4687fc8c

# block kernel 53
# arguments: #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = 1
        v37 = 1
    Finch.@finch_kernel function kernel_c0782ce9f14949e2b555050b8ee3d0b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        for v63 = 1:v36
            for v64 = 1:v37
                v0[v64,v63] &= isequal(v1[v64,v63],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v0,v26,v27,v28,v29,v30,v31,v1,v32,v33,v34,v35
    end
end)

# block kernel 54
# arguments: #unvisited_use_dense#24494 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, #unvisited_use_dense#24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ea35777206ee42f380afef8a890c32e1

# block kernel 55
# arguments: #frontier_stored#24441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#24449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #push_pull_condition#24451, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3ad1951bff924341a9020adb91c3692c

# block kernel 56
# arguments: #frontier_stored#24584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24585 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24582 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24583 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_est#24590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24581 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24581, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v41 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v42 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b88dbcf102ea476d9c08cac59ef29218(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v43,v19,v20,v21,v22,v23,v24,v25,v3,v4,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24429_alt#24516_nnz_count#24520 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#24429_alt#24516_nnz_count#24520_local#30710 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24429_alt#24516_nnz_count#24520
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Scalar{0, Int64}(0)
        v38 = 1
        v39 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_6c8e5178ea6c4fa7907763613b0c2225(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
        v35 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v39
                let v67 = v0[v66,v65]
                    if !isequal(v67,0.0)
                        for v68 = 1:v41
                            v35[v68,v65] += ((v67 * v1[v68,v66]) * v2[v68,v65])
                        end
                    end
                end
            end
        end
        v37 .= 0
        for v69 = 1:v38
            for v70 = 1:v41
                v37[] += !isequal(v35[v70,v69],0.0)
            end
        end
        v36 .= 0
        v36[] := v37[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v35,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v1,v28,v29,v30,v31,v0,v32,v33,v2,v34,v36
    end
end)

# block kernel 58
# arguments: ###frontier#24429_alt#24516_stored#24591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_stored#24592 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24593 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24594 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24581 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_to_sparse#24595 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_to_sparse#24595, ##frontier#24429_use_dense#24581, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_91d7211704e4477f9c695c88ac7ed46a

# block kernel 59
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24581 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24581, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_73b8430ab53040b9b7360e4afd47ab9f

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24581 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24581, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = 1
        v38 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_e0079e0dc6804c748001584e1d1f3f6d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v40)
        v36 .= 0.0
        for v64 = 1:v37
            for v65 = 1:v38
                let v66 = v0[v65,v64]
                    if !isequal(v66,0.0)
                        for v67 = 1:v40
                            let v68 = v2[v67,v64]
                                let v69 = v1[v67,v65]
                                    if !isequal(((v66 * v69) * v68),0.0)
                                        v36[v67,v64] += ((v66 * v69) * v68)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v36,v26,v27,v28,v1,v29,v30,v31,v32,v0,v33,v34,v2,v35
    end
end)

# block kernel 61
# arguments: ##frontier#24429_use_dense#24581 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4349cd325b9f43238d5aa74e3ad36fbe

# block kernel 62
# arguments: #frontier_stored#24599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24602 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24603 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24597 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24598 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_est#24605 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24596 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24596, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v41 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v42 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c3cf4ba9d8ae4062982a650b6ac4e680(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v2,v5,v14,v15,v16,v43,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24429_alt#24516_nnz_count#24520 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#31249 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#24429_alt#24516_nnz_count#24520_local#31356 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24429_alt#24516_nnz_count#24520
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.ShortCircuitScalar{0.0, Float64}()
        v38 = Finch.Scalar{0, Int64}(0)
        v39 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_c26289ab8a97444cb5dfd7366d112236(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v35 .= 0.0
        v38 .= 0
        for v66 = 1:v39
            for v67 = 1:v41
                let v68 = v2[v67,v66]
                    if !isequal(v68,false)
                        v37 .= 0.0
                        for v69 = 1:v40
                            v37[] += ((v0[Finch.follow(v69),v66] * v1[v69,v67]) * v68)
                        end
                        v35[v67,v66] += v37[]
                        v38[] += !isequal(v37[],0.0)
                    end
                end
            end
        end
        v36 .= 0
        v36[] := v38[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v35,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v0,v32,v33,v2,v34,v36
    end
end)

# block kernel 64
# arguments: ###frontier#24429_alt#24516_stored#24606 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_stored#24607 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24608 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24609 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24596 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_to_sparse#24610 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_to_sparse#24610, ##frontier#24429_use_dense#24596, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_91d7211704e4477f9c695c88ac7ed46a

# block kernel 65
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24596 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24596, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_73b8430ab53040b9b7360e4afd47ab9f

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24596 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#31359 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24596, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.ShortCircuitScalar{0.0, Float64}()
        v38 = 1
        v39 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_7f91e85365d0492ab8270a846d56b934(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v36 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v40
                let v67 = v2[v66,v65]
                    if !isequal(v67,false)
                        v37 .= 0.0
                        for v68 = 1:v39
                            v37[] += ((v0[Finch.follow(v68),v65] * v1[v68,v66]) * v67)
                        end
                        if !isequal(v37[],0.0)
                            v36[v66,v65] += v37[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v36,v25,v26,v27,v28,v29,v30,v31,v32,v0,v33,v34,v2,v35
    end
end)

# block kernel 67
# arguments: ##frontier#24429_use_dense#24596 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4349cd325b9f43238d5aa74e3ad36fbe

# block kernel 68
# arguments: #frontier_stored#24441 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24442 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#24449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #push_pull_condition#24451, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3ad1951bff924341a9020adb91c3692c

# block kernel 69
# arguments: #frontier_stored#24614 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24615 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24616 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24619 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24612 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24613 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_est#24620 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24611, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v41 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v42 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6791076c73204d40b366bdd8b49c350b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v43,v19,v20,v21,v22,v23,v24,v25,v26,v27,v3,v4,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24429_alt#24516_nnz_count#24520 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#24429_alt#24516_nnz_count#24520_local#32117 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24429_alt#24516_nnz_count#24520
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Scalar{0, Int64}(0)
        v38 = 1
        v39 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_0af634cf2c70476d8c7ac811cc9b36a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
        v35 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v39
                let v67 = v0[v66,v65]
                    if !isequal(v67,0.0)
                        for v68 = 1:v41
                            v35[v68,v65] += ((v67 * v1[v68,v66]) * v2[Finch.follow(v68),v65])
                        end
                    end
                end
            end
        end
        v37 .= 0
        for v69 = 1:v38
            for v70 = 1:v41
                v37[] += !isequal(v35[v70,v69],0.0)
            end
        end
        v36 .= 0
        v36[] := v37[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v35,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v2,v26,v1,v27,v28,v29,v30,v0,v31,v32,v33,v34,v36
    end
end)

# block kernel 71
# arguments: ###frontier#24429_alt#24516_stored#24621 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_stored#24622 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24623 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24624 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_to_sparse#24625 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_to_sparse#24625, ##frontier#24429_use_dense#24611, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_91d7211704e4477f9c695c88ac7ed46a

# block kernel 72
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24611, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_73b8430ab53040b9b7360e4afd47ab9f

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24611, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = 1
        v38 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_b40010865725414b9f14bebebd149aef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v40)
        v36 .= 0.0
        for v64 = 1:v37
            for v65 = 1:v38
                let v66 = v0[v65,v64]
                    if !isequal(v66,0.0)
                        for v67 = 1:v40
                            let v68 = v2[Finch.follow(v67),v64]
                                let v69 = v1[v67,v65]
                                    if !isequal(((v66 * v69) * v68),0.0)
                                        v36[v67,v64] += ((v66 * v69) * v68)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v36,v26,v2,v27,v1,v28,v29,v30,v31,v0,v32,v33,v34,v35
    end
end)

# block kernel 74
# arguments: ##frontier#24429_use_dense#24611 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4349cd325b9f43238d5aa74e3ad36fbe

# block kernel 75
# arguments: #frontier_stored#24629 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24630 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#24468_stored#24632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24627 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24628 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_est#24635 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24626 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24626, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v33 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v41 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v42 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v43 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d6d0289e173049d18cc8c2c062df8441(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v2,v5,v16,v43,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24429_alt#24516_nnz_count#24520 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#32656 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#24429_alt#24516_nnz_count#24520_local#32763 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24429_alt#24516_nnz_count#24520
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
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v37 = Finch.ShortCircuitScalar{0.0, Float64}()
        v38 = Finch.Scalar{0, Int64}(0)
        v39 = 1
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_0e9669fada5e4158b80b284fb2fb123c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v35 .= 0.0
        v38 .= 0
        for v66 = 1:v39
            for v67 = 1:v41
                let v68 = v2[v67,v66]
                    if !isequal(v68,false)
                        v37 .= 0.0
                        for v69 = 1:v40
                            v37[] += ((v0[Finch.follow(v69),v66] * v1[v69,v67]) * v68)
                        end
                        v35[v67,v66] += v37[]
                        v38[] += !isequal(v37[],0.0)
                    end
                end
            end
        end
        v36 .= 0
        v36[] := v38[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v35,v1,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v2,v25,v26,v27,v28,v29,v30,v0,v31,v32,v33,v34,v36
    end
end)

# block kernel 77
# arguments: ###frontier#24429_alt#24516_stored#24636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_stored#24637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24429_alt#24516_size#24638 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24429_alt#24516_size#24639 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24626 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_to_sparse#24640 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_to_sparse#24640, ##frontier#24429_use_dense#24626, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_91d7211704e4477f9c695c88ac7ed46a

# block kernel 78
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_use_dense#24626 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24626, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_73b8430ab53040b9b7360e4afd47ab9f

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_use_dense#24626 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#32766 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_use_dense#24626, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v31 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.ShortCircuitScalar{0.0, Float64}()
        v38 = 1
        v39 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_6e5a8504e68e42cfa11a8bfec280b339(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v36 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v40
                let v67 = v2[v66,v65]
                    if !isequal(v67,false)
                        v37 .= 0.0
                        for v68 = 1:v39
                            v37[] += ((v0[Finch.follow(v68),v65] * v1[v68,v66]) * v67)
                        end
                        if !isequal(v37[],0.0)
                            v36[v66,v65] += v37[]
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v36,v25,v2,v26,v27,v28,v29,v30,v31,v0,v32,v33,v34,v35
    end
end)

# block kernel 80
# arguments: ##frontier#24429_use_dense#24626 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4349cd325b9f43238d5aa74e3ad36fbe

# block kernel 81
# arguments: ##frontier#24429_stored#24460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_stored#24461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_size#24458 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24452_size#24459 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#24462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v41 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v42 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6deab7eb20b941a3a6e99e7091e1cf2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v41[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v42[] := (v41[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v42,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40
    end
end)

# block kernel 82
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#24452_nnz_count#24456 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#24452_nnz_count#24456_local#33513 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#24452_nnz_count#24456
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v38 = Finch.Scalar{0, Int64}(0)
        v39 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_09e07a59e1324398abb2bb67d483ffe8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v36 .= 0.0
        v38 .= 0
        for v66 = 1:v39
            for v67 = 1:v40
                let v68 = v0[v67,v66]
                    v36[v67,v66] <<Finch.initwrite(0.0)>>= v68
                    v38[] += !isequal(v68,0.0)
                end
            end
        end
        v37 .= 0
        v37[] := v38[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v36,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v37
    end
end)

# block kernel 83
# arguments: ##frontier_alt#24452_stored#24463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_stored#24464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_size#24465 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24452_size#24466 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#24467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_to_sparse#24467, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v38 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v39 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v40 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v41 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v42 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_46276a609dae40aab58853fafdc58e6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v41[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v42 .= false
        v42[] <<Finch.initwrite(false)>>= !(v41[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v42,v41,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40
    end
end)

# block kernel 84
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_e349364878044f528b9b1decc9fdb58a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        v37 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v39
                let v67 = v0[v66,v65]
                    if !isequal(v67,0.0)
                        v37[v66,v65] <<Finch.initwrite(0.0)>>= v67
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v37,v33,v34,v35,v36
    end
end)

# block kernel 85
# arguments: ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e349364878044f528b9b1decc9fdb58a

# block kernel 86
# arguments: ##frontier#24429_stored#24460 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_stored#24461 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_size#24458 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24452_size#24459 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#24462 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6deab7eb20b941a3a6e99e7091e1cf2f

# block kernel 87
# arguments: #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#24452_nnz_count#24456 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#24452_nnz_count#24456_local#34057 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#24452_nnz_count#24456
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v30 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v37 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v38 = Finch.Scalar{0, Int64}(0)
        v39 = 1
        v40 = 1
    Finch.@finch_kernel function kernel_c88f1be52bd44f4bb5887147b5c8b617(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v36 .= 0.0
        v38 .= 0
        for v66 = 1:v39
            for v67 = 1:v40
                let v68 = v0[v67,v66]
                    v36[v67,v66] <<Finch.initwrite(0.0)>>= v68
                    v38[] += !isequal(v68,0.0)
                end
            end
        end
        v37 .= 0
        v37[] := v38[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v36,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v37
    end
end)

# block kernel 88
# arguments: ##frontier_alt#24452_stored#24463 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_stored#24464 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24452_size#24465 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24452_size#24466 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#24467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_to_sparse#24467, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_46276a609dae40aab58853fafdc58e6f

# block kernel 89
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_5a44d228866b44d98cb12c6652478f82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        v37 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v39
                let v67 = v0[v66,v65]
                    if !isequal(v67,0.0)
                        v37[v66,v65] <<Finch.initwrite(0.0)>>= v67
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v25,v26,v27,v28,v29,v30,v31,v32,v37,v33,v34,v35,v36
    end
end)

# block kernel 90
# arguments: #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = 1
        v39 = 1
    Finch.@finch_kernel function kernel_ab79748d402040749b1f04ba80a24def(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
        v37 .= 0.0
        for v65 = 1:v38
            for v66 = 1:v39
                let v67 = v0[v66,v65]
                    if !isequal(v67,0.0)
                        v37[v66,v65] <<Finch.initwrite(0.0)>>= v67
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v0,v24,v25,v26,v27,v28,v29,v30,v31,v32,v37,v33,v34,v35,v36
    end
end)

# block kernel 91
# arguments: #frontier_use_dense#24457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_in_dense#24455, #frontier_use_dense#24457, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4714175d7131402d8293ccc29e6bd988(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v38 .= false
        v38[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v38,v0,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37
    end
end)

# block kernel 92
# arguments: #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#34490 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_in_dense#24455, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v28 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v29 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v30 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v32 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v33 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v39 = Finch.Scalar{false, Bool}(false)
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_7e031e5b53904875851f883a334e7b0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v39 .= false
        for v67 = 1:v40
            for v68 = 1:v41
                v39[] |= (v0[v68,v67] > 0.0)
            end
        end
        v38 .= false
        v38[] := v39[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v0,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v38,v35,v36,v37
    end
end)

# block kernel 93
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24440_stored#24447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24574 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24601 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24604 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24440_stored#24634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24429_alt#24516 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24557 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24558 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24617 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24618 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24429 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24452 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#24455 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#24468 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#34600 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#24440_stored#24447, ##G_T#24440_stored#24448, ##G_T#24440_stored#24541, ##G_T#24440_stored#24544, ##G_T#24440_stored#24571, ##G_T#24440_stored#24574, ##G_T#24440_stored#24601, ##G_T#24440_stored#24604, ##G_T#24440_stored#24631, ##G_T#24440_stored#24634, ##frontier#24429_alt#24516, ##frontier#24429_in_dense#24519, #G_T#24440, #G_stored#24444, #G_stored#24445, #G_stored#24527, #G_stored#24528, #G_stored#24557, #G_stored#24558, #G_stored#24587, #G_stored#24588, #G_stored#24617, #G_stored#24618, #frontier#24429, #frontier_alt#24452, #frontier_in_dense#24455, #unvisited_alt#24468, #unvisited_in_dense#24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v25 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v27 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v28 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v29 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v30 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v31 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v32 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v33 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v34 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v35 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v36 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v37 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v38 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v39 = Finch.Scalar{false, Bool}(false)
        v40 = 1
        v41 = 1
    Finch.@finch_kernel function kernel_281cad14bd1149589e5bd4e27a814b84(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v39 .= false
        for v67 = 1:v40
            for v68 = 1:v41
                v39[] |= (v0[v68,v67] > 0.0)
            end
        end
        v38 .= false
        v38[] := v39[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v0,v34,v38,v35,v36,v37
    end
end)

# block kernel 94
# arguments: #unvisited_in_dense#24471 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24429_in_dense#24519 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#24515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24429_in_dense#24519, #unvisited_in_alt#24515, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3911e7c8d5a640ff82c15cc973a8d812(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#24437 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#24437, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0ff230d1327548bd90f657e92a6ca60a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#24437 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24641, #W_in_dense#24644, #condition#24437, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_2cb1746d6f97411f8f0a94fd6b29c75a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 97
# arguments: #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#24437 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24641, #W_in_dense#24644, #condition#24437, #upd_alt#24657, #upd_in_dense#24660, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a86cb0326bea4812a33b090cc0a88551(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24423 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#24424 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24425 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24438 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#24438_local#34800 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#24424, #H_size#24425, #H_slice#24423, #W_alt#24641, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_39848cf38dbe45feaf414e097ba3ee9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#24423_stored#24649 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24423_stored#24650 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#24641_size#24647 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#24641_size#24648 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24424 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24425 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24423 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#24651 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#24646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24424, #H_size#24425, #H_slice#24423, #W_alt#24641, #W_use_dense#24646, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_4536e169b44a4dd0bfe0330af79ecefc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: #H_slice#24423 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24424 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24425 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#24641_nnz_count#24645 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#24641_nnz_count#24645_local#34909 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#24424, #H_size#24425, #W_alt#24641, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#24641_nnz_count#24645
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
    Finch.@finch_kernel function kernel_644158b05820401da9487255c9c856fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#24641_stored#24652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#24641_stored#24653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#24641_size#24654 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#24641_size#24655 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24424 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24425 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#24646 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#24656 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24424, #H_size#24425, #W_alt#24641, #W_to_sparse#24656, #W_use_dense#24646, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_5afb859ddd274ed5917b8ba18af39268(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 102
# arguments: #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24424 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24425 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#24646 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#24424, #H_size#24425, #W_alt#24641, #W_use_dense#24646, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_84c7e16785724c45be12e69581f08405(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#24423 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24424 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24425 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#24646 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#24424, #H_size#24425, #W_alt#24641, #W_use_dense#24646, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_869c39722a4e474a8902191c99524e7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#24646 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#24424 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24425 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24424, #H_size#24425, #W_alt#24641, #W_in_dense#24644, #W_use_dense#24646, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d33b0f8d41014c97857a6034d116f20a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24426 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#24646 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24439 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#24439_local#35153 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#24426, #W_alt#24641, #W_in_dense#24644, #W_use_dense#24646, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d50d14cbda324e33bf88252b0ca96afe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#24426_stored#24665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24426_stored#24666 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24657_size#24663 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#24657_size#24664 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24426 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#24667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#24662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24426, #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_use_dense#24662, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f9033088fb2c4b8e80c89567e973435b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 107
# arguments: #H_slice#24426 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#24657_nnz_count#24661 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#24657_nnz_count#24661_local#35261 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#24657_nnz_count#24661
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
    Finch.@finch_kernel function kernel_0d716989a41a48adb4832a20fcb8719a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#24657_stored#24668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24657_stored#24669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24657_size#24670 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#24657_size#24671 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24662 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#24672 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_to_sparse#24672, #upd_use_dense#24662, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f83f1d9390d24207aa2e03c3f9688d1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 109
# arguments: #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#24662 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_use_dense#24662, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1f2ca9cdbc294b41bd24ec55a950e280(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#24426 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24662 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_use_dense#24662, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3385d574ab89475094208929756e250a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#24662 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_in_dense#24660, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ea8e3cf49173461abab6c4098e76caac(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 112
# arguments: ##H_slice#24426_stored#24676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24426_stored#24677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24657_size#24674 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#24657_size#24675 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24426 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#24678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#24673 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24426, #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_use_dense#24673, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_f9033088fb2c4b8e80c89567e973435b

# block kernel 113
# arguments: #H_slice#24426 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#24657_nnz_count#24661 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#24657_nnz_count#24661_local#35554 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#24657_nnz_count#24661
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
    Finch.@finch_kernel function kernel_19e29d2e15494cac8b3c5f895ffc2aee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#24657_stored#24679 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24657_stored#24680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#24657_size#24681 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#24657_size#24682 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24673 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#24683 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_to_sparse#24683, #upd_use_dense#24673, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_f83f1d9390d24207aa2e03c3f9688d1f

# block kernel 115
# arguments: #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#24673 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_use_dense#24673, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_1f2ca9cdbc294b41bd24ec55a950e280

# block kernel 116
# arguments: #H_slice#24426 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#24673 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_use_dense#24673, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_89fb48e4a47d486daca2912ea15c538b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#24673 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_in_dense#24660, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_ea8e3cf49173461abab6c4098e76caac

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#24660 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_in_dense#24660, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_afdc6a7581a3428f8401318f46655edd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24660 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#24641, #W_in_dense#24644, #upd_alt#24657, #upd_in_dense#24660, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_89907412c79d496d86b2f5b774c686e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#24641 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#24644 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#24657 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#24660 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#24434 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#24437 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#24641, #W_in_dense#24644, #condition#24437, #upd_alt#24657, #upd_in_dense#24660, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a53a63f8ff214fb5a2f9bcca3b423f13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#24432 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#35888 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_60f85472692c4ec7ad1e085bdd89a877(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_24472, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_24472_local_24733, _init_arg_24430, _init_arg_24431, _frontier_24429, _G_T_24440, _G_stored_24444, _G_stored_24445, __G_T_24440_stored_24447, __G_T_24440_stored_24448, _init_arg_24453, _init_arg_24454, _frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, _frontier_in_dense_24455, _init_arg_24469, _init_arg_24470, _unvisited_alt_24468, _unvisited_in_dense_24471, _init_arg_24517, _init_arg_24518, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, __frontier_24429_in_dense_24519, _G_stored_24527, _G_stored_24528, __G_T_24440_stored_24541, __G_T_24440_stored_24544, _G_stored_24557, _G_stored_24558, __G_T_24440_stored_24571, __G_T_24440_stored_24574, _G_stored_24587, _G_stored_24588, __G_T_24440_stored_24601, __G_T_24440_stored_24604, _G_stored_24617, _G_stored_24618, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _init_arg_24436, __init_arg_24436_local_25143, _unvisited_size_24474, _unvisited_size_24475, _unvisited_stored_24476, _unvisited_stored_24477, _unvisited_est_24478, _unvisited_use_dense_24473, _unvisited_nnz_delta_25464, __unvisited_nnz_delta_25464_local_25570, _unvisited_stored_24479, _unvisited_stored_24480, _unvisited_size_24481, _unvisited_size_24482, _unvisited_to_sparse_24483, _unvisited_size_24484, _unvisited_size_24485, __unvisited_alt_24468_stored_24486, __unvisited_alt_24468_stored_24487, _unvisited_est_24488, __unvisited_nnz_count_24472_local_26094, _unvisited_stored_24489, _unvisited_stored_24490, _unvisited_size_24491, _unvisited_size_24492, _unvisited_to_sparse_24493, _frontier_stored_24441, _unvisited_stored_24442, _frontier_stored_24443, _unvisited_stored_24446, _push_pull_cost_24449, _push_pull_cost_24450, _push_pull_condition_24451, ___frontier_24429_alt_24516_size_24522, ___frontier_24429_alt_24516_size_24523, __frontier_alt_24452_stored_24524, _unvisited_stored_24525, __frontier_alt_24452_stored_24526, _unvisited_stored_24529, __frontier_24429_est_24530, __frontier_24429_use_dense_24521, ____frontier_24429_alt_24516_nnz_count_24520_local_26742, ___frontier_24429_alt_24516_stored_24531, ___frontier_24429_alt_24516_stored_24532, ___frontier_24429_alt_24516_size_24533, ___frontier_24429_alt_24516_size_24534, __frontier_24429_to_sparse_24535, ___frontier_24429_alt_24516_size_24537, ___frontier_24429_alt_24516_size_24538, __frontier_alt_24452_stored_24539, _unvisited_stored_24540, _unvisited_stored_24542, __frontier_alt_24452_size_24543, __frontier_24429_est_24545, __frontier_24429_use_dense_24536, _short_circuit_27281, ____frontier_24429_alt_24516_nnz_count_24520_local_27388, ___frontier_24429_alt_24516_stored_24546, ___frontier_24429_alt_24516_stored_24547, ___frontier_24429_alt_24516_size_24548, ___frontier_24429_alt_24516_size_24549, __frontier_24429_to_sparse_24550, _short_circuit_27391, ___frontier_24429_alt_24516_size_24552, ___frontier_24429_alt_24516_size_24553, __frontier_alt_24452_stored_24554, __unvisited_alt_24468_stored_24555, __frontier_alt_24452_stored_24556, __unvisited_alt_24468_stored_24559, __frontier_24429_est_24560, __frontier_24429_use_dense_24551, ____frontier_24429_alt_24516_nnz_count_24520_local_28149, ___frontier_24429_alt_24516_stored_24561, ___frontier_24429_alt_24516_stored_24562, ___frontier_24429_alt_24516_size_24563, ___frontier_24429_alt_24516_size_24564, __frontier_24429_to_sparse_24565, ___frontier_24429_alt_24516_size_24567, ___frontier_24429_alt_24516_size_24568, __frontier_alt_24452_stored_24569, __unvisited_alt_24468_stored_24570, __unvisited_alt_24468_stored_24572, __frontier_alt_24452_size_24573, __frontier_24429_est_24575, __frontier_24429_use_dense_24566, _short_circuit_28688, ____frontier_24429_alt_24516_nnz_count_24520_local_28795, ___frontier_24429_alt_24516_stored_24576, ___frontier_24429_alt_24516_stored_24577, ___frontier_24429_alt_24516_size_24578, ___frontier_24429_alt_24516_size_24579, __frontier_24429_to_sparse_24580, _short_circuit_28798, __init_arg_24436_local_25251, _unvisited_size_24495, _unvisited_size_24496, _unvisited_stored_24497, _unvisited_stored_24498, _unvisited_est_24499, _unvisited_use_dense_24494, _unvisited_nnz_delta_29432, __unvisited_nnz_delta_29432_local_29538, _unvisited_stored_24500, _unvisited_stored_24501, _unvisited_size_24502, _unvisited_size_24503, _unvisited_to_sparse_24504, _unvisited_size_24505, _unvisited_size_24506, __unvisited_alt_24468_stored_24507, __unvisited_alt_24468_stored_24508, _unvisited_est_24509, __unvisited_nnz_count_24472_local_30062, _unvisited_stored_24510, _unvisited_stored_24511, _unvisited_size_24512, _unvisited_size_24513, _unvisited_to_sparse_24514, ___frontier_24429_alt_24516_size_24582, ___frontier_24429_alt_24516_size_24583, _frontier_stored_24584, _unvisited_stored_24585, _frontier_stored_24586, _unvisited_stored_24589, __frontier_24429_est_24590, __frontier_24429_use_dense_24581, ____frontier_24429_alt_24516_nnz_count_24520_local_30710, ___frontier_24429_alt_24516_stored_24591, ___frontier_24429_alt_24516_stored_24592, ___frontier_24429_alt_24516_size_24593, ___frontier_24429_alt_24516_size_24594, __frontier_24429_to_sparse_24595, ___frontier_24429_alt_24516_size_24597, ___frontier_24429_alt_24516_size_24598, _frontier_stored_24599, _unvisited_stored_24600, _unvisited_stored_24602, _frontier_stored_24603, __frontier_24429_est_24605, __frontier_24429_use_dense_24596, _short_circuit_31249, ____frontier_24429_alt_24516_nnz_count_24520_local_31356, ___frontier_24429_alt_24516_stored_24606, ___frontier_24429_alt_24516_stored_24607, ___frontier_24429_alt_24516_size_24608, ___frontier_24429_alt_24516_size_24609, __frontier_24429_to_sparse_24610, _short_circuit_31359, ___frontier_24429_alt_24516_size_24612, ___frontier_24429_alt_24516_size_24613, _frontier_stored_24614, __unvisited_alt_24468_stored_24615, _frontier_stored_24616, __unvisited_alt_24468_stored_24619, __frontier_24429_est_24620, __frontier_24429_use_dense_24611, ____frontier_24429_alt_24516_nnz_count_24520_local_32117, ___frontier_24429_alt_24516_stored_24621, ___frontier_24429_alt_24516_stored_24622, ___frontier_24429_alt_24516_size_24623, ___frontier_24429_alt_24516_size_24624, __frontier_24429_to_sparse_24625, ___frontier_24429_alt_24516_size_24627, ___frontier_24429_alt_24516_size_24628, _frontier_stored_24629, __unvisited_alt_24468_stored_24630, __unvisited_alt_24468_stored_24632, _frontier_stored_24633, __frontier_24429_est_24635, __frontier_24429_use_dense_24626, _short_circuit_32656, ____frontier_24429_alt_24516_nnz_count_24520_local_32763, ___frontier_24429_alt_24516_stored_24636, ___frontier_24429_alt_24516_stored_24637, ___frontier_24429_alt_24516_size_24638, ___frontier_24429_alt_24516_size_24639, __frontier_24429_to_sparse_24640, _short_circuit_32766, __frontier_alt_24452_size_24458, __frontier_alt_24452_size_24459, __frontier_24429_stored_24460, __frontier_24429_stored_24461, _frontier_est_24462, _frontier_use_dense_24457, ___frontier_alt_24452_nnz_count_24456_local_33513, __frontier_alt_24452_stored_24463, __frontier_alt_24452_stored_24464, __frontier_alt_24452_size_24465, __frontier_alt_24452_size_24466, _frontier_to_sparse_24467, ___frontier_alt_24452_nnz_count_24456_local_34057, _nonempty_local_34490, _nonempty_local_34600, _unvisited_in_alt_24515, _condition_24437, _init_arg_24642, _init_arg_24643, _W_alt_24641, __W_alt_24641_nnz_count_24645, _W_in_dense_24644, _init_arg_24658, _init_arg_24659, _upd_alt_24657, __upd_alt_24657_nnz_count_24661, _upd_in_dense_24660, _H_size_24424, _H_size_24425, _H_slice_24423, _init_arg_24438, __init_arg_24438_local_34800, __W_alt_24641_size_24647, __W_alt_24641_size_24648, __H_slice_24423_stored_24649, __H_slice_24423_stored_24650, _W_est_24651, _W_use_dense_24646, ___W_alt_24641_nnz_count_24645_local_34909, __W_alt_24641_stored_24652, __W_alt_24641_stored_24653, __W_alt_24641_size_24654, __W_alt_24641_size_24655, _W_to_sparse_24656, _H_slice_24426, _init_arg_24439, __init_arg_24439_local_35153, __upd_alt_24657_size_24663, __upd_alt_24657_size_24664, __H_slice_24426_stored_24665, __H_slice_24426_stored_24666, _upd_est_24667, _upd_use_dense_24662, ___upd_alt_24657_nnz_count_24661_local_35261, __upd_alt_24657_stored_24668, __upd_alt_24657_stored_24669, __upd_alt_24657_size_24670, __upd_alt_24657_size_24671, _upd_to_sparse_24672, __upd_alt_24657_size_24674, __upd_alt_24657_size_24675, __H_slice_24426_stored_24676, __H_slice_24426_stored_24677, _upd_est_24678, _upd_use_dense_24673, ___upd_alt_24657_nnz_count_24661_local_35554, __upd_alt_24657_stored_24679, __upd_alt_24657_stored_24680, __upd_alt_24657_size_24681, __upd_alt_24657_size_24682, _upd_to_sparse_24683, _d_24434, centrality, _centrality_24432, _nS0_local_35888
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_24472 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_24472 = glam_release!(_unvisited_nnz_count_24472, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_24472 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_24472_local_24733 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_24472, ) = kernel_e6edb358e68f49bb8f55443fecab7eef(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_24472, __unvisited_nnz_count_24472_local_24733, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_24472_local_24733 = glam_release!(__unvisited_nnz_count_24472_local_24733, glam_args)
    _init_arg_24430 = glam_size(frontier, 0)
    _init_arg_24431 = glam_size(frontier, 1)
    _frontier_24429 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24430[]) * Int(_init_arg_24431[]))), Int(_init_arg_24431[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24430[]) + 1)), zeros(Bool, Int(_init_arg_24430[]) * Int(_init_arg_24431[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24430[])))
    _init_arg_24430 = glam_release!(_init_arg_24430, glam_args)
    _init_arg_24431 = glam_release!(_init_arg_24431, glam_args)
    _G_T_24440 = glam_transpose(G, (1, 0,))
    _G_stored_24444 = glam_dimension_size(G, 0)
    _G_stored_24445 = glam_dimension_size(G, 1)
    __G_T_24440_stored_24447 = glam_dimension_size(_G_T_24440, 0)
    __G_T_24440_stored_24448 = glam_dimension_size(_G_T_24440, 1)
    _init_arg_24453 = glam_size(frontier, 0)
    _init_arg_24454 = glam_size(frontier, 1)
    _frontier_alt_24452 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24453[]) * Int(_init_arg_24454[]))), Int(_init_arg_24454[])), Int(_init_arg_24453[])))
    _init_arg_24453 = glam_release!(_init_arg_24453, glam_args)
    _init_arg_24454 = glam_release!(_init_arg_24454, glam_args)
    __frontier_alt_24452_nnz_count_24456 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_24455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, _G_T_24440, _G_stored_24444, _G_stored_24445, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_1cb53f661aa44769b4a32c9430d8a58d(__G_T_24440_stored_24447, __G_T_24440_stored_24448, _G_T_24440, _G_stored_24444, _G_stored_24445, _frontier_24429, _frontier_alt_24452, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_24455)
    _init_arg_24469 = glam_size(unvisited, 0)
    _init_arg_24470 = glam_size(unvisited, 1)
    _unvisited_alt_24468 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_24469[]) * Int(_init_arg_24470[]))), Int(_init_arg_24470[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24469[]) + 1)), zeros(Bool, Int(_init_arg_24469[]) * Int(_init_arg_24470[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24469[])))
    _init_arg_24469 = glam_release!(_init_arg_24469, glam_args)
    _init_arg_24470 = glam_release!(_init_arg_24470, glam_args)
    _unvisited_in_dense_24471 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, _G_T_24440, _G_stored_24444, _G_stored_24445, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_6917d1938480478db4b12a20a1229379(__G_T_24440_stored_24447, __G_T_24440_stored_24448, _G_T_24440, _G_stored_24444, _G_stored_24445, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_24471)
    _init_arg_24517 = glam_size(_frontier_24429, 0)
    _init_arg_24518 = glam_size(_frontier_24429, 1)
    __frontier_24429_alt_24516 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24517[]) * Int(_init_arg_24518[]))), Int(_init_arg_24518[])), Int(_init_arg_24517[])))
    _init_arg_24517 = glam_release!(_init_arg_24517, glam_args)
    _init_arg_24518 = glam_release!(_init_arg_24518, glam_args)
    ___frontier_24429_alt_24516_nnz_count_24520 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_cb14761717684228a1a503df192b3df9(__G_T_24440_stored_24447, __G_T_24440_stored_24448, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_24429_in_dense_24519)
    _G_stored_24527 = glam_dimension_size(G, 0)
    _G_stored_24528 = glam_dimension_size(G, 1)
    __G_T_24440_stored_24541 = glam_dimension_size(_G_T_24440, 0)
    __G_T_24440_stored_24544 = glam_dimension_size(_G_T_24440, 1)
    _G_stored_24557 = glam_dimension_size(G, 0)
    _G_stored_24558 = glam_dimension_size(G, 1)
    __G_T_24440_stored_24571 = glam_dimension_size(_G_T_24440, 0)
    __G_T_24440_stored_24574 = glam_dimension_size(_G_T_24440, 1)
    _G_stored_24587 = glam_dimension_size(G, 0)
    _G_stored_24588 = glam_dimension_size(G, 1)
    __G_T_24440_stored_24601 = glam_dimension_size(_G_T_24440, 0)
    __G_T_24440_stored_24604 = glam_dimension_size(_G_T_24440, 1)
    _G_stored_24617 = glam_dimension_size(G, 0)
    _G_stored_24618 = glam_dimension_size(G, 1)
    __G_T_24440_stored_24631 = glam_dimension_size(_G_T_24440, 0)
    __G_T_24440_stored_24634 = glam_dimension_size(_G_T_24440, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a67a07b64c2749229a0f6415e5c76504(d, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_24429_in_dense_24519 = glam_release!(__frontier_24429_in_dense_24519, glam_args)
        if _frontier_in_dense_24455[]
            _frontier_in_dense_24455 = glam_release!(_frontier_in_dense_24455, glam_args)
            _init_arg_24436 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_24436_local_25143 = Finch.Scalar{0, Int64}(0)
            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1ae8f84c97b44919bf401fab6c0b9053(paths, _frontier_alt_24452, d, H, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_alt_24468, _unvisited_in_dense_24471, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_24436, __init_arg_24436_local_25143, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_24436_local_25143 = glam_release!(__init_arg_24436_local_25143, glam_args)
            _init_arg_24436 = glam_release!(_init_arg_24436, glam_args)
            if _unvisited_in_dense_24471[]
                _unvisited_in_dense_24471 = glam_release!(_unvisited_in_dense_24471, glam_args)
                _unvisited_size_24474 = glam_size(unvisited, 0)
                _unvisited_size_24475 = glam_size(unvisited, 1)
                _unvisited_stored_24476 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                _unvisited_stored_24477 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                _unvisited_est_24478 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9f11b79b1c0f4a46b5ad8422a6aba1e6(_unvisited_stored_24476, _unvisited_stored_24477, _unvisited_size_24474, _unvisited_size_24475, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_24478, _unvisited_use_dense_24473)
                _unvisited_est_24478 = glam_release!(_unvisited_est_24478, glam_args)
                _unvisited_size_24474 = glam_release!(_unvisited_size_24474, glam_args)
                _unvisited_size_24475 = glam_release!(_unvisited_size_24475, glam_args)
                _unvisited_stored_24476 = glam_release!(_unvisited_stored_24476, glam_args)
                _unvisited_stored_24477 = glam_release!(_unvisited_stored_24477, glam_args)
                if _unvisited_use_dense_24473[]
                    _unvisited_nnz_delta_25464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_25464_local_25570 = Finch.Scalar{0, Int64}(0)
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_24472, ) = kernel_3ebc393bcab44e5f878e69b8667900d8(unvisited, _frontier_alt_24452, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_24472, _unvisited_nnz_delta_25464, __unvisited_nnz_delta_25464_local_25570, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_25464_local_25570 = glam_release!(__unvisited_nnz_delta_25464_local_25570, glam_args)
                    _unvisited_nnz_delta_25464 = glam_release!(_unvisited_nnz_delta_25464, glam_args)
                    _unvisited_use_dense_24473 = glam_release!(_unvisited_use_dense_24473, glam_args)
                    _unvisited_stored_24479 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                    _unvisited_stored_24480 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                    _unvisited_size_24481 = glam_size(unvisited, 0)
                    _unvisited_size_24482 = glam_size(unvisited, 1)
                    _unvisited_use_dense_24473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24483 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_to_sparse_24483, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a11b773080b14ae1bd5f9ccfa21b80fd(_unvisited_stored_24479, _unvisited_stored_24480, _unvisited_size_24481, _unvisited_size_24482, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_24473, _unvisited_to_sparse_24483)
                    _unvisited_size_24481 = glam_release!(_unvisited_size_24481, glam_args)
                    _unvisited_size_24482 = glam_release!(_unvisited_size_24482, glam_args)
                    _unvisited_stored_24479 = glam_release!(_unvisited_stored_24479, glam_args)
                    _unvisited_stored_24480 = glam_release!(_unvisited_stored_24480, glam_args)
                    if _unvisited_to_sparse_24483[]
                        _unvisited_to_sparse_24483 = glam_release!(_unvisited_to_sparse_24483, glam_args)
                        _unvisited_alt_24468 = glam_release!(_unvisited_alt_24468, glam_args)
                        _unvisited_alt_24468 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1bd6a9aadd454c7db589430d4687fc8c(unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24468, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24483 = glam_release!(_unvisited_to_sparse_24483, glam_args)
                    end
                else
                    _unvisited_alt_24468 = glam_release!(_unvisited_alt_24468, glam_args)
                    _unvisited_alt_24468 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bc4ecd1f2855491f99aaa968796bf755(unvisited, _frontier_alt_24452, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24468, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_24471 = glam_release!(_unvisited_in_dense_24471, glam_args)
                _unvisited_size_24484 = glam_size(unvisited, 0)
                _unvisited_size_24485 = glam_size(unvisited, 1)
                __unvisited_alt_24468_stored_24486 = glam_dimension_size(_unvisited_alt_24468, 0)
                __unvisited_alt_24468_stored_24487 = glam_dimension_size(_unvisited_alt_24468, 1)
                _unvisited_est_24488 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9f11b79b1c0f4a46b5ad8422a6aba1e6(__unvisited_alt_24468_stored_24486, __unvisited_alt_24468_stored_24487, _unvisited_size_24484, _unvisited_size_24485, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_24488, _unvisited_use_dense_24473)
                __unvisited_alt_24468_stored_24486 = glam_release!(__unvisited_alt_24468_stored_24486, glam_args)
                __unvisited_alt_24468_stored_24487 = glam_release!(__unvisited_alt_24468_stored_24487, glam_args)
                _unvisited_est_24488 = glam_release!(_unvisited_est_24488, glam_args)
                _unvisited_size_24484 = glam_release!(_unvisited_size_24484, glam_args)
                _unvisited_size_24485 = glam_release!(_unvisited_size_24485, glam_args)
                if _unvisited_use_dense_24473[]
                    _unvisited_nnz_count_24472 = glam_release!(_unvisited_nnz_count_24472, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_24468, 0), finch_size(_unvisited_alt_24468, 1), ))
                    _unvisited_nnz_count_24472 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_24472_local_26094 = Finch.Scalar{0, Int64}(0)
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_24472, ) = kernel_d099bf6d468a41afb191416008229f9a(_unvisited_alt_24468, _frontier_alt_24452, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_24472, __unvisited_nnz_count_24472_local_26094, finch_size(_unvisited_alt_24468, 0), finch_size(_unvisited_alt_24468, 1))
                    __unvisited_nnz_count_24472_local_26094 = glam_release!(__unvisited_nnz_count_24472_local_26094, glam_args)
                    _unvisited_use_dense_24473 = glam_release!(_unvisited_use_dense_24473, glam_args)
                    _unvisited_stored_24489 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                    _unvisited_stored_24490 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                    _unvisited_size_24491 = glam_size(unvisited, 0)
                    _unvisited_size_24492 = glam_size(unvisited, 1)
                    _unvisited_use_dense_24473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_to_sparse_24493, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a11b773080b14ae1bd5f9ccfa21b80fd(_unvisited_stored_24489, _unvisited_stored_24490, _unvisited_size_24491, _unvisited_size_24492, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_24473, _unvisited_to_sparse_24493)
                    _unvisited_size_24491 = glam_release!(_unvisited_size_24491, glam_args)
                    _unvisited_size_24492 = glam_release!(_unvisited_size_24492, glam_args)
                    _unvisited_stored_24489 = glam_release!(_unvisited_stored_24489, glam_args)
                    _unvisited_stored_24490 = glam_release!(_unvisited_stored_24490, glam_args)
                    if _unvisited_to_sparse_24493[]
                        _unvisited_to_sparse_24493 = glam_release!(_unvisited_to_sparse_24493, glam_args)
                        _unvisited_alt_24468 = glam_release!(_unvisited_alt_24468, glam_args)
                        _unvisited_alt_24468 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1bd6a9aadd454c7db589430d4687fc8c(unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24468, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24493 = glam_release!(_unvisited_to_sparse_24493, glam_args)
                    end
                else
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_068e0c1497504fb6817c47f0c0946c11(_unvisited_alt_24468, _frontier_alt_24452, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_24468, 0), finch_size(_unvisited_alt_24468, 1))
                end
            end
            _unvisited_in_dense_24471 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, _unvisited_use_dense_24473, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ea35777206ee42f380afef8a890c32e1(_unvisited_use_dense_24473, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_24471)
            _frontier_stored_24441 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 0)
            if _unvisited_use_dense_24473[]
                _unvisited_use_dense_24473 = glam_release!(_unvisited_use_dense_24473, glam_args)
                _unvisited_stored_24442 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                _frontier_stored_24443 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 1)
                _unvisited_stored_24446 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                _push_pull_cost_24449 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_24450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_24451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _push_pull_condition_24451, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3ad1951bff924341a9020adb91c3692c(_frontier_stored_24441, _unvisited_stored_24442, _frontier_stored_24443, _G_stored_24444, _G_stored_24445, _unvisited_stored_24446, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_24449, _push_pull_cost_24450, _push_pull_condition_24451)
                _frontier_stored_24441 = glam_release!(_frontier_stored_24441, glam_args)
                _frontier_stored_24443 = glam_release!(_frontier_stored_24443, glam_args)
                _push_pull_cost_24449 = glam_release!(_push_pull_cost_24449, glam_args)
                _push_pull_cost_24450 = glam_release!(_push_pull_cost_24450, glam_args)
                _unvisited_stored_24442 = glam_release!(_unvisited_stored_24442, glam_args)
                _unvisited_stored_24446 = glam_release!(_unvisited_stored_24446, glam_args)
                if _push_pull_condition_24451[]
                    _push_pull_condition_24451 = glam_release!(_push_pull_condition_24451, glam_args)
                    ___frontier_24429_alt_24516_size_24522 = glam_size(__frontier_24429_alt_24516, 0)
                    ___frontier_24429_alt_24516_size_24523 = glam_size(__frontier_24429_alt_24516, 1)
                    __frontier_alt_24452_stored_24524 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 0)
                    _unvisited_stored_24525 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                    __frontier_alt_24452_stored_24526 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 1)
                    _unvisited_stored_24529 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                    __frontier_24429_est_24530 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24429_use_dense_24521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24521, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_623a0a1d3b974e46aa4c9501f9ac1dfa(__frontier_alt_24452_stored_24524, _unvisited_stored_24525, __frontier_alt_24452_stored_24526, _G_stored_24527, _G_stored_24528, _unvisited_stored_24529, ___frontier_24429_alt_24516_size_24522, ___frontier_24429_alt_24516_size_24523, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_est_24530, __frontier_24429_use_dense_24521)
                    ___frontier_24429_alt_24516_size_24522 = glam_release!(___frontier_24429_alt_24516_size_24522, glam_args)
                    ___frontier_24429_alt_24516_size_24523 = glam_release!(___frontier_24429_alt_24516_size_24523, glam_args)
                    __frontier_24429_est_24530 = glam_release!(__frontier_24429_est_24530, glam_args)
                    __frontier_alt_24452_stored_24524 = glam_release!(__frontier_alt_24452_stored_24524, glam_args)
                    __frontier_alt_24452_stored_24526 = glam_release!(__frontier_alt_24452_stored_24526, glam_args)
                    _unvisited_stored_24525 = glam_release!(_unvisited_stored_24525, glam_args)
                    _unvisited_stored_24529 = glam_release!(_unvisited_stored_24529, glam_args)
                    if __frontier_24429_use_dense_24521[]
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
                        __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
                        __frontier_24429_alt_24516 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24452, 0), finch_size(G, 1), ))
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_24429_alt_24516_nnz_count_24520_local_26742 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24429_alt_24516_nnz_count_24520, ) = kernel_a8aa70f131114fcba96cd9a22489a950(_frontier_alt_24452, G, unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_alt_24468, _unvisited_in_dense_24471, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, ____frontier_24429_alt_24516_nnz_count_24520_local_26742, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), finch_size(G, 1))
                        ____frontier_24429_alt_24516_nnz_count_24520_local_26742 = glam_release!(____frontier_24429_alt_24516_nnz_count_24520_local_26742, glam_args)
                        __frontier_24429_use_dense_24521 = glam_release!(__frontier_24429_use_dense_24521, glam_args)
                        ___frontier_24429_alt_24516_stored_24531 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
                        ___frontier_24429_alt_24516_stored_24532 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
                        ___frontier_24429_alt_24516_size_24533 = glam_size(__frontier_24429_alt_24516, 0)
                        ___frontier_24429_alt_24516_size_24534 = glam_size(__frontier_24429_alt_24516, 1)
                        __frontier_24429_use_dense_24521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24429_to_sparse_24535 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_to_sparse_24535, __frontier_24429_use_dense_24521, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_91d7211704e4477f9c695c88ac7ed46a(___frontier_24429_alt_24516_stored_24531, ___frontier_24429_alt_24516_stored_24532, ___frontier_24429_alt_24516_size_24533, ___frontier_24429_alt_24516_size_24534, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_use_dense_24521, __frontier_24429_to_sparse_24535)
                        ___frontier_24429_alt_24516_size_24533 = glam_release!(___frontier_24429_alt_24516_size_24533, glam_args)
                        ___frontier_24429_alt_24516_size_24534 = glam_release!(___frontier_24429_alt_24516_size_24534, glam_args)
                        ___frontier_24429_alt_24516_stored_24531 = glam_release!(___frontier_24429_alt_24516_stored_24531, glam_args)
                        ___frontier_24429_alt_24516_stored_24532 = glam_release!(___frontier_24429_alt_24516_stored_24532, glam_args)
                        if __frontier_24429_to_sparse_24535[]
                            __frontier_24429_to_sparse_24535 = glam_release!(__frontier_24429_to_sparse_24535, glam_args)
                            _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                            _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24521, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_73b8430ab53040b9b7360e4afd47ab9f(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_use_dense_24521, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                        else
                            __frontier_24429_to_sparse_24535 = glam_release!(__frontier_24429_to_sparse_24535, glam_args)
                        end
                    else
                        _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                        _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24452, 0), finch_size(G, 1), ))
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24521, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_61db163dfd5045ff95f1b7b72ed9e805(_frontier_alt_24452, G, unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24521, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _unvisited_alt_24468, _unvisited_in_dense_24471, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_24429, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), finch_size(G, 1))
                    end
                    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4349cd325b9f43238d5aa74e3ad36fbe(__frontier_24429_use_dense_24521, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_in_dense_24519)
                    __frontier_24429_use_dense_24521 = glam_release!(__frontier_24429_use_dense_24521, glam_args)
                else
                    _push_pull_condition_24451 = glam_release!(_push_pull_condition_24451, glam_args)
                    ___frontier_24429_alt_24516_size_24537 = glam_size(__frontier_24429_alt_24516, 0)
                    ___frontier_24429_alt_24516_size_24538 = glam_size(__frontier_24429_alt_24516, 1)
                    __frontier_alt_24452_stored_24539 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 0)
                    _unvisited_stored_24540 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                    _unvisited_stored_24542 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                    __frontier_alt_24452_size_24543 = glam_size(_frontier_alt_24452, 1)
                    __frontier_24429_est_24545 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24429_use_dense_24536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24536, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0021de27e8444d97b84105509ed50974(__frontier_alt_24452_stored_24539, _unvisited_stored_24540, __G_T_24440_stored_24541, _unvisited_stored_24542, __frontier_alt_24452_size_24543, __G_T_24440_stored_24544, ___frontier_24429_alt_24516_size_24537, ___frontier_24429_alt_24516_size_24538, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_est_24545, __frontier_24429_use_dense_24536)
                    ___frontier_24429_alt_24516_size_24537 = glam_release!(___frontier_24429_alt_24516_size_24537, glam_args)
                    ___frontier_24429_alt_24516_size_24538 = glam_release!(___frontier_24429_alt_24516_size_24538, glam_args)
                    __frontier_24429_est_24545 = glam_release!(__frontier_24429_est_24545, glam_args)
                    __frontier_alt_24452_size_24543 = glam_release!(__frontier_alt_24452_size_24543, glam_args)
                    __frontier_alt_24452_stored_24539 = glam_release!(__frontier_alt_24452_stored_24539, glam_args)
                    _unvisited_stored_24540 = glam_release!(_unvisited_stored_24540, glam_args)
                    _unvisited_stored_24542 = glam_release!(_unvisited_stored_24542, glam_args)
                    if __frontier_24429_use_dense_24536[]
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
                        __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
                        __frontier_24429_alt_24516 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24452, 0), finch_size(_G_T_24440, 0), ))
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_27281 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_24429_alt_24516_nnz_count_24520_local_27388 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24429_alt_24516_nnz_count_24520, ) = kernel_0b9ea4fbde8943bb9de7318515ca1bc7(_frontier_alt_24452, _G_T_24440, unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, _short_circuit_27281, ____frontier_24429_alt_24516_nnz_count_24520_local_27388, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), finch_size(_G_T_24440, 0))
                        ____frontier_24429_alt_24516_nnz_count_24520_local_27388 = glam_release!(____frontier_24429_alt_24516_nnz_count_24520_local_27388, glam_args)
                        __frontier_24429_use_dense_24536 = glam_release!(__frontier_24429_use_dense_24536, glam_args)
                        _short_circuit_27281 = glam_release!(_short_circuit_27281, glam_args)
                        ___frontier_24429_alt_24516_stored_24546 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
                        ___frontier_24429_alt_24516_stored_24547 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
                        ___frontier_24429_alt_24516_size_24548 = glam_size(__frontier_24429_alt_24516, 0)
                        ___frontier_24429_alt_24516_size_24549 = glam_size(__frontier_24429_alt_24516, 1)
                        __frontier_24429_use_dense_24536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24429_to_sparse_24550 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_to_sparse_24550, __frontier_24429_use_dense_24536, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_91d7211704e4477f9c695c88ac7ed46a(___frontier_24429_alt_24516_stored_24546, ___frontier_24429_alt_24516_stored_24547, ___frontier_24429_alt_24516_size_24548, ___frontier_24429_alt_24516_size_24549, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_use_dense_24536, __frontier_24429_to_sparse_24550)
                        ___frontier_24429_alt_24516_size_24548 = glam_release!(___frontier_24429_alt_24516_size_24548, glam_args)
                        ___frontier_24429_alt_24516_size_24549 = glam_release!(___frontier_24429_alt_24516_size_24549, glam_args)
                        ___frontier_24429_alt_24516_stored_24546 = glam_release!(___frontier_24429_alt_24516_stored_24546, glam_args)
                        ___frontier_24429_alt_24516_stored_24547 = glam_release!(___frontier_24429_alt_24516_stored_24547, glam_args)
                        if __frontier_24429_to_sparse_24550[]
                            __frontier_24429_to_sparse_24550 = glam_release!(__frontier_24429_to_sparse_24550, glam_args)
                            _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                            _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24536, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_73b8430ab53040b9b7360e4afd47ab9f(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_use_dense_24536, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                        else
                            __frontier_24429_to_sparse_24550 = glam_release!(__frontier_24429_to_sparse_24550, glam_args)
                        end
                    else
                        _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                        _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24452, 0), finch_size(_G_T_24440, 0), ))
                        _short_circuit_27391 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24536, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c23da258fb0e42d3996beee7fac35db5(_frontier_alt_24452, _G_T_24440, unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24536, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_24429, _short_circuit_27391, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), finch_size(_G_T_24440, 0))
                        _short_circuit_27391 = glam_release!(_short_circuit_27391, glam_args)
                    end
                    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4349cd325b9f43238d5aa74e3ad36fbe(__frontier_24429_use_dense_24536, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_in_dense_24519)
                    __frontier_24429_use_dense_24536 = glam_release!(__frontier_24429_use_dense_24536, glam_args)
                end
            else
                _unvisited_use_dense_24473 = glam_release!(_unvisited_use_dense_24473, glam_args)
                _unvisited_stored_24442 = glam_dimension_size(_unvisited_alt_24468, 0)
                _frontier_stored_24443 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 1)
                _unvisited_stored_24446 = glam_dimension_size(_unvisited_alt_24468, 1)
                _push_pull_cost_24449 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_24450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_24451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _push_pull_condition_24451, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3ad1951bff924341a9020adb91c3692c(_frontier_stored_24441, _unvisited_stored_24442, _frontier_stored_24443, _G_stored_24444, _G_stored_24445, _unvisited_stored_24446, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_24449, _push_pull_cost_24450, _push_pull_condition_24451)
                _frontier_stored_24441 = glam_release!(_frontier_stored_24441, glam_args)
                _frontier_stored_24443 = glam_release!(_frontier_stored_24443, glam_args)
                _push_pull_cost_24449 = glam_release!(_push_pull_cost_24449, glam_args)
                _push_pull_cost_24450 = glam_release!(_push_pull_cost_24450, glam_args)
                _unvisited_stored_24442 = glam_release!(_unvisited_stored_24442, glam_args)
                _unvisited_stored_24446 = glam_release!(_unvisited_stored_24446, glam_args)
                if _push_pull_condition_24451[]
                    _push_pull_condition_24451 = glam_release!(_push_pull_condition_24451, glam_args)
                    ___frontier_24429_alt_24516_size_24552 = glam_size(__frontier_24429_alt_24516, 0)
                    ___frontier_24429_alt_24516_size_24553 = glam_size(__frontier_24429_alt_24516, 1)
                    __frontier_alt_24452_stored_24554 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 0)
                    __unvisited_alt_24468_stored_24555 = glam_dimension_size(_unvisited_alt_24468, 0)
                    __frontier_alt_24452_stored_24556 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 1)
                    __unvisited_alt_24468_stored_24559 = glam_dimension_size(_unvisited_alt_24468, 1)
                    __frontier_24429_est_24560 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24429_use_dense_24551 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24551, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_47be8a06babf46daac631aa8f736d066(__frontier_alt_24452_stored_24554, __unvisited_alt_24468_stored_24555, __frontier_alt_24452_stored_24556, _G_stored_24557, _G_stored_24558, __unvisited_alt_24468_stored_24559, ___frontier_24429_alt_24516_size_24552, ___frontier_24429_alt_24516_size_24553, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_est_24560, __frontier_24429_use_dense_24551)
                    ___frontier_24429_alt_24516_size_24552 = glam_release!(___frontier_24429_alt_24516_size_24552, glam_args)
                    ___frontier_24429_alt_24516_size_24553 = glam_release!(___frontier_24429_alt_24516_size_24553, glam_args)
                    __frontier_24429_est_24560 = glam_release!(__frontier_24429_est_24560, glam_args)
                    __frontier_alt_24452_stored_24554 = glam_release!(__frontier_alt_24452_stored_24554, glam_args)
                    __frontier_alt_24452_stored_24556 = glam_release!(__frontier_alt_24452_stored_24556, glam_args)
                    __unvisited_alt_24468_stored_24555 = glam_release!(__unvisited_alt_24468_stored_24555, glam_args)
                    __unvisited_alt_24468_stored_24559 = glam_release!(__unvisited_alt_24468_stored_24559, glam_args)
                    if __frontier_24429_use_dense_24551[]
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
                        __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
                        __frontier_24429_alt_24516 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24452, 0), finch_size(G, 1), ))
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_24429_alt_24516_nnz_count_24520_local_28149 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24429_alt_24516_nnz_count_24520, ) = kernel_c60e99e0ef044ff19943be456a533ef2(_frontier_alt_24452, G, _unvisited_alt_24468, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_in_dense_24471, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, ____frontier_24429_alt_24516_nnz_count_24520_local_28149, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), finch_size(G, 1))
                        ____frontier_24429_alt_24516_nnz_count_24520_local_28149 = glam_release!(____frontier_24429_alt_24516_nnz_count_24520_local_28149, glam_args)
                        __frontier_24429_use_dense_24551 = glam_release!(__frontier_24429_use_dense_24551, glam_args)
                        ___frontier_24429_alt_24516_stored_24561 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
                        ___frontier_24429_alt_24516_stored_24562 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
                        ___frontier_24429_alt_24516_size_24563 = glam_size(__frontier_24429_alt_24516, 0)
                        ___frontier_24429_alt_24516_size_24564 = glam_size(__frontier_24429_alt_24516, 1)
                        __frontier_24429_use_dense_24551 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24429_to_sparse_24565 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_to_sparse_24565, __frontier_24429_use_dense_24551, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_91d7211704e4477f9c695c88ac7ed46a(___frontier_24429_alt_24516_stored_24561, ___frontier_24429_alt_24516_stored_24562, ___frontier_24429_alt_24516_size_24563, ___frontier_24429_alt_24516_size_24564, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_use_dense_24551, __frontier_24429_to_sparse_24565)
                        ___frontier_24429_alt_24516_size_24563 = glam_release!(___frontier_24429_alt_24516_size_24563, glam_args)
                        ___frontier_24429_alt_24516_size_24564 = glam_release!(___frontier_24429_alt_24516_size_24564, glam_args)
                        ___frontier_24429_alt_24516_stored_24561 = glam_release!(___frontier_24429_alt_24516_stored_24561, glam_args)
                        ___frontier_24429_alt_24516_stored_24562 = glam_release!(___frontier_24429_alt_24516_stored_24562, glam_args)
                        if __frontier_24429_to_sparse_24565[]
                            __frontier_24429_to_sparse_24565 = glam_release!(__frontier_24429_to_sparse_24565, glam_args)
                            _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                            _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24551, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_73b8430ab53040b9b7360e4afd47ab9f(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_use_dense_24551, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                        else
                            __frontier_24429_to_sparse_24565 = glam_release!(__frontier_24429_to_sparse_24565, glam_args)
                        end
                    else
                        _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                        _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24452, 0), finch_size(G, 1), ))
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24551, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f3486d7e54e4449191cb1afa00b7c5ea(_frontier_alt_24452, G, _unvisited_alt_24468, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24551, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _unvisited_in_dense_24471, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), finch_size(G, 1))
                    end
                    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4349cd325b9f43238d5aa74e3ad36fbe(__frontier_24429_use_dense_24551, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_in_dense_24519)
                    __frontier_24429_use_dense_24551 = glam_release!(__frontier_24429_use_dense_24551, glam_args)
                else
                    _push_pull_condition_24451 = glam_release!(_push_pull_condition_24451, glam_args)
                    ___frontier_24429_alt_24516_size_24567 = glam_size(__frontier_24429_alt_24516, 0)
                    ___frontier_24429_alt_24516_size_24568 = glam_size(__frontier_24429_alt_24516, 1)
                    __frontier_alt_24452_stored_24569 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 0)
                    __unvisited_alt_24468_stored_24570 = glam_dimension_size(_unvisited_alt_24468, 0)
                    __unvisited_alt_24468_stored_24572 = glam_dimension_size(_unvisited_alt_24468, 1)
                    __frontier_alt_24452_size_24573 = glam_size(_frontier_alt_24452, 1)
                    __frontier_24429_est_24575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24429_use_dense_24566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24566, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d4acecd40f8447aa821e8b81722996b5(__frontier_alt_24452_stored_24569, __unvisited_alt_24468_stored_24570, __G_T_24440_stored_24571, __unvisited_alt_24468_stored_24572, __frontier_alt_24452_size_24573, __G_T_24440_stored_24574, ___frontier_24429_alt_24516_size_24567, ___frontier_24429_alt_24516_size_24568, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_est_24575, __frontier_24429_use_dense_24566)
                    ___frontier_24429_alt_24516_size_24567 = glam_release!(___frontier_24429_alt_24516_size_24567, glam_args)
                    ___frontier_24429_alt_24516_size_24568 = glam_release!(___frontier_24429_alt_24516_size_24568, glam_args)
                    __frontier_24429_est_24575 = glam_release!(__frontier_24429_est_24575, glam_args)
                    __frontier_alt_24452_size_24573 = glam_release!(__frontier_alt_24452_size_24573, glam_args)
                    __frontier_alt_24452_stored_24569 = glam_release!(__frontier_alt_24452_stored_24569, glam_args)
                    __unvisited_alt_24468_stored_24570 = glam_release!(__unvisited_alt_24468_stored_24570, glam_args)
                    __unvisited_alt_24468_stored_24572 = glam_release!(__unvisited_alt_24468_stored_24572, glam_args)
                    if __frontier_24429_use_dense_24566[]
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
                        __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
                        __frontier_24429_alt_24516 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24452, 0), finch_size(_G_T_24440, 0), ))
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_28688 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_24429_alt_24516_nnz_count_24520_local_28795 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24429_alt_24516_nnz_count_24520, ) = kernel_3d6c68260fcb47988dd2034e8e38cb40(_frontier_alt_24452, _G_T_24440, _unvisited_alt_24468, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, _short_circuit_28688, ____frontier_24429_alt_24516_nnz_count_24520_local_28795, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), finch_size(_G_T_24440, 0))
                        ____frontier_24429_alt_24516_nnz_count_24520_local_28795 = glam_release!(____frontier_24429_alt_24516_nnz_count_24520_local_28795, glam_args)
                        __frontier_24429_use_dense_24566 = glam_release!(__frontier_24429_use_dense_24566, glam_args)
                        _short_circuit_28688 = glam_release!(_short_circuit_28688, glam_args)
                        ___frontier_24429_alt_24516_stored_24576 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
                        ___frontier_24429_alt_24516_stored_24577 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
                        ___frontier_24429_alt_24516_size_24578 = glam_size(__frontier_24429_alt_24516, 0)
                        ___frontier_24429_alt_24516_size_24579 = glam_size(__frontier_24429_alt_24516, 1)
                        __frontier_24429_use_dense_24566 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24429_to_sparse_24580 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_to_sparse_24580, __frontier_24429_use_dense_24566, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_91d7211704e4477f9c695c88ac7ed46a(___frontier_24429_alt_24516_stored_24576, ___frontier_24429_alt_24516_stored_24577, ___frontier_24429_alt_24516_size_24578, ___frontier_24429_alt_24516_size_24579, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_use_dense_24566, __frontier_24429_to_sparse_24580)
                        ___frontier_24429_alt_24516_size_24578 = glam_release!(___frontier_24429_alt_24516_size_24578, glam_args)
                        ___frontier_24429_alt_24516_size_24579 = glam_release!(___frontier_24429_alt_24516_size_24579, glam_args)
                        ___frontier_24429_alt_24516_stored_24576 = glam_release!(___frontier_24429_alt_24516_stored_24576, glam_args)
                        ___frontier_24429_alt_24516_stored_24577 = glam_release!(___frontier_24429_alt_24516_stored_24577, glam_args)
                        if __frontier_24429_to_sparse_24580[]
                            __frontier_24429_to_sparse_24580 = glam_release!(__frontier_24429_to_sparse_24580, glam_args)
                            _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                            _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24566, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_73b8430ab53040b9b7360e4afd47ab9f(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_use_dense_24566, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                        else
                            __frontier_24429_to_sparse_24580 = glam_release!(__frontier_24429_to_sparse_24580, glam_args)
                        end
                    else
                        _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                        _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24452, 0), finch_size(_G_T_24440, 0), ))
                        _short_circuit_28798 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24566, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a8e633e69b449ff9d6a84c2afb7db37(_frontier_alt_24452, _G_T_24440, _unvisited_alt_24468, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24566, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, _short_circuit_28798, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), finch_size(_G_T_24440, 0))
                        _short_circuit_28798 = glam_release!(_short_circuit_28798, glam_args)
                    end
                    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4349cd325b9f43238d5aa74e3ad36fbe(__frontier_24429_use_dense_24566, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_in_dense_24519)
                    __frontier_24429_use_dense_24566 = glam_release!(__frontier_24429_use_dense_24566, glam_args)
                end
            end
        else
            _frontier_in_dense_24455 = glam_release!(_frontier_in_dense_24455, glam_args)
            _init_arg_24436 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_24436_local_25251 = Finch.Scalar{0, Int64}(0)
            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2d0f2e82ab324bc39458bce2a40f536a(paths, frontier, d, H, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, W, bc_update, nS0, unvisited, upd, _init_arg_24436, __init_arg_24436_local_25251, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_24436_local_25251 = glam_release!(__init_arg_24436_local_25251, glam_args)
            _init_arg_24436 = glam_release!(_init_arg_24436, glam_args)
            if _unvisited_in_dense_24471[]
                _unvisited_in_dense_24471 = glam_release!(_unvisited_in_dense_24471, glam_args)
                _unvisited_size_24495 = glam_size(unvisited, 0)
                _unvisited_size_24496 = glam_size(unvisited, 1)
                _unvisited_stored_24497 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                _unvisited_stored_24498 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                _unvisited_est_24499 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9f11b79b1c0f4a46b5ad8422a6aba1e6(_unvisited_stored_24497, _unvisited_stored_24498, _unvisited_size_24495, _unvisited_size_24496, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_24499, _unvisited_use_dense_24494)
                _unvisited_est_24499 = glam_release!(_unvisited_est_24499, glam_args)
                _unvisited_size_24495 = glam_release!(_unvisited_size_24495, glam_args)
                _unvisited_size_24496 = glam_release!(_unvisited_size_24496, glam_args)
                _unvisited_stored_24497 = glam_release!(_unvisited_stored_24497, glam_args)
                _unvisited_stored_24498 = glam_release!(_unvisited_stored_24498, glam_args)
                if _unvisited_use_dense_24494[]
                    _unvisited_nnz_delta_29432 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_29432_local_29538 = Finch.Scalar{0, Int64}(0)
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_24472, ) = kernel_daedf27730c54ad6a3cd8132a508f11f(unvisited, frontier, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_24472, _unvisited_nnz_delta_29432, __unvisited_nnz_delta_29432_local_29538, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_29432_local_29538 = glam_release!(__unvisited_nnz_delta_29432_local_29538, glam_args)
                    _unvisited_nnz_delta_29432 = glam_release!(_unvisited_nnz_delta_29432, glam_args)
                    _unvisited_use_dense_24494 = glam_release!(_unvisited_use_dense_24494, glam_args)
                    _unvisited_stored_24500 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                    _unvisited_stored_24501 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                    _unvisited_size_24502 = glam_size(unvisited, 0)
                    _unvisited_size_24503 = glam_size(unvisited, 1)
                    _unvisited_use_dense_24494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_to_sparse_24504, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a11b773080b14ae1bd5f9ccfa21b80fd(_unvisited_stored_24500, _unvisited_stored_24501, _unvisited_size_24502, _unvisited_size_24503, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_24494, _unvisited_to_sparse_24504)
                    _unvisited_size_24502 = glam_release!(_unvisited_size_24502, glam_args)
                    _unvisited_size_24503 = glam_release!(_unvisited_size_24503, glam_args)
                    _unvisited_stored_24500 = glam_release!(_unvisited_stored_24500, glam_args)
                    _unvisited_stored_24501 = glam_release!(_unvisited_stored_24501, glam_args)
                    if _unvisited_to_sparse_24504[]
                        _unvisited_to_sparse_24504 = glam_release!(_unvisited_to_sparse_24504, glam_args)
                        _unvisited_alt_24468 = glam_release!(_unvisited_alt_24468, glam_args)
                        _unvisited_alt_24468 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1bd6a9aadd454c7db589430d4687fc8c(unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24468, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24504 = glam_release!(_unvisited_to_sparse_24504, glam_args)
                    end
                else
                    _unvisited_alt_24468 = glam_release!(_unvisited_alt_24468, glam_args)
                    _unvisited_alt_24468 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9cd2458cf65f4d44911c13f6d6e54cbb(unvisited, frontier, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_use_dense_24494, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_24468, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_24471 = glam_release!(_unvisited_in_dense_24471, glam_args)
                _unvisited_size_24505 = glam_size(unvisited, 0)
                _unvisited_size_24506 = glam_size(unvisited, 1)
                __unvisited_alt_24468_stored_24507 = glam_dimension_size(_unvisited_alt_24468, 0)
                __unvisited_alt_24468_stored_24508 = glam_dimension_size(_unvisited_alt_24468, 1)
                _unvisited_est_24509 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_24494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9f11b79b1c0f4a46b5ad8422a6aba1e6(__unvisited_alt_24468_stored_24507, __unvisited_alt_24468_stored_24508, _unvisited_size_24505, _unvisited_size_24506, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_24509, _unvisited_use_dense_24494)
                __unvisited_alt_24468_stored_24507 = glam_release!(__unvisited_alt_24468_stored_24507, glam_args)
                __unvisited_alt_24468_stored_24508 = glam_release!(__unvisited_alt_24468_stored_24508, glam_args)
                _unvisited_est_24509 = glam_release!(_unvisited_est_24509, glam_args)
                _unvisited_size_24505 = glam_release!(_unvisited_size_24505, glam_args)
                _unvisited_size_24506 = glam_release!(_unvisited_size_24506, glam_args)
                if _unvisited_use_dense_24494[]
                    _unvisited_nnz_count_24472 = glam_release!(_unvisited_nnz_count_24472, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_24468, 0), finch_size(_unvisited_alt_24468, 1), ))
                    _unvisited_nnz_count_24472 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_24472_local_30062 = Finch.Scalar{0, Int64}(0)
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_24472, ) = kernel_64a967802bb44a73ab2a7deb69c73ae1(_unvisited_alt_24468, frontier, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_24472, __unvisited_nnz_count_24472_local_30062, finch_size(_unvisited_alt_24468, 0), finch_size(_unvisited_alt_24468, 1))
                    __unvisited_nnz_count_24472_local_30062 = glam_release!(__unvisited_nnz_count_24472_local_30062, glam_args)
                    _unvisited_use_dense_24494 = glam_release!(_unvisited_use_dense_24494, glam_args)
                    _unvisited_stored_24510 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                    _unvisited_stored_24511 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                    _unvisited_size_24512 = glam_size(unvisited, 0)
                    _unvisited_size_24513 = glam_size(unvisited, 1)
                    _unvisited_use_dense_24494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_24514 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_to_sparse_24514, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a11b773080b14ae1bd5f9ccfa21b80fd(_unvisited_stored_24510, _unvisited_stored_24511, _unvisited_size_24512, _unvisited_size_24513, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_24494, _unvisited_to_sparse_24514)
                    _unvisited_size_24512 = glam_release!(_unvisited_size_24512, glam_args)
                    _unvisited_size_24513 = glam_release!(_unvisited_size_24513, glam_args)
                    _unvisited_stored_24510 = glam_release!(_unvisited_stored_24510, glam_args)
                    _unvisited_stored_24511 = glam_release!(_unvisited_stored_24511, glam_args)
                    if _unvisited_to_sparse_24514[]
                        _unvisited_to_sparse_24514 = glam_release!(_unvisited_to_sparse_24514, glam_args)
                        _unvisited_alt_24468 = glam_release!(_unvisited_alt_24468, glam_args)
                        _unvisited_alt_24468 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1bd6a9aadd454c7db589430d4687fc8c(unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_24468, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_24514 = glam_release!(_unvisited_to_sparse_24514, glam_args)
                    end
                else
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c0782ce9f14949e2b555050b8ee3d0b0(_unvisited_alt_24468, frontier, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_use_dense_24494, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_24468, 0), finch_size(_unvisited_alt_24468, 1))
                end
            end
            _unvisited_in_dense_24471 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, _unvisited_use_dense_24494, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ea35777206ee42f380afef8a890c32e1(_unvisited_use_dense_24494, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_24471)
            _frontier_stored_24441 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_24494[]
                _unvisited_use_dense_24494 = glam_release!(_unvisited_use_dense_24494, glam_args)
                _unvisited_stored_24442 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                _frontier_stored_24443 = glam_dimension_size(frontier, 1)
                _unvisited_stored_24446 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                _push_pull_cost_24449 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_24450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_24451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _push_pull_condition_24451, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3ad1951bff924341a9020adb91c3692c(_frontier_stored_24441, _unvisited_stored_24442, _frontier_stored_24443, _G_stored_24444, _G_stored_24445, _unvisited_stored_24446, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_24449, _push_pull_cost_24450, _push_pull_condition_24451)
                _frontier_stored_24441 = glam_release!(_frontier_stored_24441, glam_args)
                _frontier_stored_24443 = glam_release!(_frontier_stored_24443, glam_args)
                _push_pull_cost_24449 = glam_release!(_push_pull_cost_24449, glam_args)
                _push_pull_cost_24450 = glam_release!(_push_pull_cost_24450, glam_args)
                _unvisited_stored_24442 = glam_release!(_unvisited_stored_24442, glam_args)
                _unvisited_stored_24446 = glam_release!(_unvisited_stored_24446, glam_args)
                if _push_pull_condition_24451[]
                    _push_pull_condition_24451 = glam_release!(_push_pull_condition_24451, glam_args)
                    ___frontier_24429_alt_24516_size_24582 = glam_size(__frontier_24429_alt_24516, 0)
                    ___frontier_24429_alt_24516_size_24583 = glam_size(__frontier_24429_alt_24516, 1)
                    _frontier_stored_24584 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_24585 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                    _frontier_stored_24586 = glam_dimension_size(frontier, 1)
                    _unvisited_stored_24589 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                    __frontier_24429_est_24590 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24429_use_dense_24581 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24581, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b88dbcf102ea476d9c08cac59ef29218(_frontier_stored_24584, _unvisited_stored_24585, _frontier_stored_24586, _G_stored_24587, _G_stored_24588, _unvisited_stored_24589, ___frontier_24429_alt_24516_size_24582, ___frontier_24429_alt_24516_size_24583, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_est_24590, __frontier_24429_use_dense_24581)
                    ___frontier_24429_alt_24516_size_24582 = glam_release!(___frontier_24429_alt_24516_size_24582, glam_args)
                    ___frontier_24429_alt_24516_size_24583 = glam_release!(___frontier_24429_alt_24516_size_24583, glam_args)
                    __frontier_24429_est_24590 = glam_release!(__frontier_24429_est_24590, glam_args)
                    _frontier_stored_24584 = glam_release!(_frontier_stored_24584, glam_args)
                    _frontier_stored_24586 = glam_release!(_frontier_stored_24586, glam_args)
                    _unvisited_stored_24585 = glam_release!(_unvisited_stored_24585, glam_args)
                    _unvisited_stored_24589 = glam_release!(_unvisited_stored_24589, glam_args)
                    if __frontier_24429_use_dense_24581[]
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
                        __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
                        __frontier_24429_alt_24516 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_24429_alt_24516_nnz_count_24520_local_30710 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24429_alt_24516_nnz_count_24520, ) = kernel_6c8e5178ea6c4fa7907763613b0c2225(frontier, G, unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, H, W, bc_update, d, nS0, paths, upd, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, ____frontier_24429_alt_24516_nnz_count_24520_local_30710, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_24429_alt_24516_nnz_count_24520_local_30710 = glam_release!(____frontier_24429_alt_24516_nnz_count_24520_local_30710, glam_args)
                        __frontier_24429_use_dense_24581 = glam_release!(__frontier_24429_use_dense_24581, glam_args)
                        ___frontier_24429_alt_24516_stored_24591 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
                        ___frontier_24429_alt_24516_stored_24592 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
                        ___frontier_24429_alt_24516_size_24593 = glam_size(__frontier_24429_alt_24516, 0)
                        ___frontier_24429_alt_24516_size_24594 = glam_size(__frontier_24429_alt_24516, 1)
                        __frontier_24429_use_dense_24581 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24429_to_sparse_24595 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_to_sparse_24595, __frontier_24429_use_dense_24581, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_91d7211704e4477f9c695c88ac7ed46a(___frontier_24429_alt_24516_stored_24591, ___frontier_24429_alt_24516_stored_24592, ___frontier_24429_alt_24516_size_24593, ___frontier_24429_alt_24516_size_24594, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_use_dense_24581, __frontier_24429_to_sparse_24595)
                        ___frontier_24429_alt_24516_size_24593 = glam_release!(___frontier_24429_alt_24516_size_24593, glam_args)
                        ___frontier_24429_alt_24516_size_24594 = glam_release!(___frontier_24429_alt_24516_size_24594, glam_args)
                        ___frontier_24429_alt_24516_stored_24591 = glam_release!(___frontier_24429_alt_24516_stored_24591, glam_args)
                        ___frontier_24429_alt_24516_stored_24592 = glam_release!(___frontier_24429_alt_24516_stored_24592, glam_args)
                        if __frontier_24429_to_sparse_24595[]
                            __frontier_24429_to_sparse_24595 = glam_release!(__frontier_24429_to_sparse_24595, glam_args)
                            _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                            _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24581, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_73b8430ab53040b9b7360e4afd47ab9f(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_use_dense_24581, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                        else
                            __frontier_24429_to_sparse_24595 = glam_release!(__frontier_24429_to_sparse_24595, glam_args)
                        end
                    else
                        _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                        _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24581, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e0079e0dc6804c748001584e1d1f3f6d(frontier, G, unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24581, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, H, W, bc_update, d, nS0, paths, upd, _frontier_24429, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4349cd325b9f43238d5aa74e3ad36fbe(__frontier_24429_use_dense_24581, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_in_dense_24519)
                    __frontier_24429_use_dense_24581 = glam_release!(__frontier_24429_use_dense_24581, glam_args)
                else
                    _push_pull_condition_24451 = glam_release!(_push_pull_condition_24451, glam_args)
                    ___frontier_24429_alt_24516_size_24597 = glam_size(__frontier_24429_alt_24516, 0)
                    ___frontier_24429_alt_24516_size_24598 = glam_size(__frontier_24429_alt_24516, 1)
                    _frontier_stored_24599 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_24600 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 0)
                    _unvisited_stored_24602 = glam_nnz(unvisited, _unvisited_nnz_count_24472, 1)
                    _frontier_stored_24603 = glam_dimension_size(frontier, 1)
                    __frontier_24429_est_24605 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24429_use_dense_24596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24596, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c3cf4ba9d8ae4062982a650b6ac4e680(_frontier_stored_24599, _unvisited_stored_24600, __G_T_24440_stored_24601, _unvisited_stored_24602, _frontier_stored_24603, __G_T_24440_stored_24604, ___frontier_24429_alt_24516_size_24597, ___frontier_24429_alt_24516_size_24598, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_est_24605, __frontier_24429_use_dense_24596)
                    ___frontier_24429_alt_24516_size_24597 = glam_release!(___frontier_24429_alt_24516_size_24597, glam_args)
                    ___frontier_24429_alt_24516_size_24598 = glam_release!(___frontier_24429_alt_24516_size_24598, glam_args)
                    __frontier_24429_est_24605 = glam_release!(__frontier_24429_est_24605, glam_args)
                    _frontier_stored_24599 = glam_release!(_frontier_stored_24599, glam_args)
                    _frontier_stored_24603 = glam_release!(_frontier_stored_24603, glam_args)
                    _unvisited_stored_24600 = glam_release!(_unvisited_stored_24600, glam_args)
                    _unvisited_stored_24602 = glam_release!(_unvisited_stored_24602, glam_args)
                    if __frontier_24429_use_dense_24596[]
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
                        __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
                        __frontier_24429_alt_24516 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_24440, 0), ))
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_31249 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_24429_alt_24516_nnz_count_24520_local_31356 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24429_alt_24516_nnz_count_24520, ) = kernel_c26289ab8a97444cb5dfd7366d112236(frontier, _G_T_24440, unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, upd, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, _short_circuit_31249, ____frontier_24429_alt_24516_nnz_count_24520_local_31356, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_24440, 0))
                        ____frontier_24429_alt_24516_nnz_count_24520_local_31356 = glam_release!(____frontier_24429_alt_24516_nnz_count_24520_local_31356, glam_args)
                        __frontier_24429_use_dense_24596 = glam_release!(__frontier_24429_use_dense_24596, glam_args)
                        _short_circuit_31249 = glam_release!(_short_circuit_31249, glam_args)
                        ___frontier_24429_alt_24516_stored_24606 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
                        ___frontier_24429_alt_24516_stored_24607 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
                        ___frontier_24429_alt_24516_size_24608 = glam_size(__frontier_24429_alt_24516, 0)
                        ___frontier_24429_alt_24516_size_24609 = glam_size(__frontier_24429_alt_24516, 1)
                        __frontier_24429_use_dense_24596 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24429_to_sparse_24610 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_to_sparse_24610, __frontier_24429_use_dense_24596, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_91d7211704e4477f9c695c88ac7ed46a(___frontier_24429_alt_24516_stored_24606, ___frontier_24429_alt_24516_stored_24607, ___frontier_24429_alt_24516_size_24608, ___frontier_24429_alt_24516_size_24609, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_use_dense_24596, __frontier_24429_to_sparse_24610)
                        ___frontier_24429_alt_24516_size_24608 = glam_release!(___frontier_24429_alt_24516_size_24608, glam_args)
                        ___frontier_24429_alt_24516_size_24609 = glam_release!(___frontier_24429_alt_24516_size_24609, glam_args)
                        ___frontier_24429_alt_24516_stored_24606 = glam_release!(___frontier_24429_alt_24516_stored_24606, glam_args)
                        ___frontier_24429_alt_24516_stored_24607 = glam_release!(___frontier_24429_alt_24516_stored_24607, glam_args)
                        if __frontier_24429_to_sparse_24610[]
                            __frontier_24429_to_sparse_24610 = glam_release!(__frontier_24429_to_sparse_24610, glam_args)
                            _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                            _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24596, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_73b8430ab53040b9b7360e4afd47ab9f(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_use_dense_24596, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                        else
                            __frontier_24429_to_sparse_24610 = glam_release!(__frontier_24429_to_sparse_24610, glam_args)
                        end
                    else
                        _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                        _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_24440, 0), ))
                        _short_circuit_31359 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24596, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7f91e85365d0492ab8270a846d56b934(frontier, _G_T_24440, unvisited, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24596, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, upd, _frontier_24429, _short_circuit_31359, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_24440, 0))
                        _short_circuit_31359 = glam_release!(_short_circuit_31359, glam_args)
                    end
                    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4349cd325b9f43238d5aa74e3ad36fbe(__frontier_24429_use_dense_24596, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_in_dense_24519)
                    __frontier_24429_use_dense_24596 = glam_release!(__frontier_24429_use_dense_24596, glam_args)
                end
            else
                _unvisited_use_dense_24494 = glam_release!(_unvisited_use_dense_24494, glam_args)
                _unvisited_stored_24442 = glam_dimension_size(_unvisited_alt_24468, 0)
                _frontier_stored_24443 = glam_dimension_size(frontier, 1)
                _unvisited_stored_24446 = glam_dimension_size(_unvisited_alt_24468, 1)
                _push_pull_cost_24449 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_24450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_24451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _push_pull_condition_24451, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3ad1951bff924341a9020adb91c3692c(_frontier_stored_24441, _unvisited_stored_24442, _frontier_stored_24443, _G_stored_24444, _G_stored_24445, _unvisited_stored_24446, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_24449, _push_pull_cost_24450, _push_pull_condition_24451)
                _frontier_stored_24441 = glam_release!(_frontier_stored_24441, glam_args)
                _frontier_stored_24443 = glam_release!(_frontier_stored_24443, glam_args)
                _push_pull_cost_24449 = glam_release!(_push_pull_cost_24449, glam_args)
                _push_pull_cost_24450 = glam_release!(_push_pull_cost_24450, glam_args)
                _unvisited_stored_24442 = glam_release!(_unvisited_stored_24442, glam_args)
                _unvisited_stored_24446 = glam_release!(_unvisited_stored_24446, glam_args)
                if _push_pull_condition_24451[]
                    _push_pull_condition_24451 = glam_release!(_push_pull_condition_24451, glam_args)
                    ___frontier_24429_alt_24516_size_24612 = glam_size(__frontier_24429_alt_24516, 0)
                    ___frontier_24429_alt_24516_size_24613 = glam_size(__frontier_24429_alt_24516, 1)
                    _frontier_stored_24614 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_24468_stored_24615 = glam_dimension_size(_unvisited_alt_24468, 0)
                    _frontier_stored_24616 = glam_dimension_size(frontier, 1)
                    __unvisited_alt_24468_stored_24619 = glam_dimension_size(_unvisited_alt_24468, 1)
                    __frontier_24429_est_24620 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24429_use_dense_24611 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24611, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6791076c73204d40b366bdd8b49c350b(_frontier_stored_24614, __unvisited_alt_24468_stored_24615, _frontier_stored_24616, _G_stored_24617, _G_stored_24618, __unvisited_alt_24468_stored_24619, ___frontier_24429_alt_24516_size_24612, ___frontier_24429_alt_24516_size_24613, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_est_24620, __frontier_24429_use_dense_24611)
                    ___frontier_24429_alt_24516_size_24612 = glam_release!(___frontier_24429_alt_24516_size_24612, glam_args)
                    ___frontier_24429_alt_24516_size_24613 = glam_release!(___frontier_24429_alt_24516_size_24613, glam_args)
                    __frontier_24429_est_24620 = glam_release!(__frontier_24429_est_24620, glam_args)
                    __unvisited_alt_24468_stored_24615 = glam_release!(__unvisited_alt_24468_stored_24615, glam_args)
                    __unvisited_alt_24468_stored_24619 = glam_release!(__unvisited_alt_24468_stored_24619, glam_args)
                    _frontier_stored_24614 = glam_release!(_frontier_stored_24614, glam_args)
                    _frontier_stored_24616 = glam_release!(_frontier_stored_24616, glam_args)
                    if __frontier_24429_use_dense_24611[]
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
                        __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
                        __frontier_24429_alt_24516 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_24429_alt_24516_nnz_count_24520_local_32117 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24429_alt_24516_nnz_count_24520, ) = kernel_0af634cf2c70476d8c7ac811cc9b36a0(frontier, G, _unvisited_alt_24468, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_in_dense_24471, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, ____frontier_24429_alt_24516_nnz_count_24520_local_32117, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_24429_alt_24516_nnz_count_24520_local_32117 = glam_release!(____frontier_24429_alt_24516_nnz_count_24520_local_32117, glam_args)
                        __frontier_24429_use_dense_24611 = glam_release!(__frontier_24429_use_dense_24611, glam_args)
                        ___frontier_24429_alt_24516_stored_24621 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
                        ___frontier_24429_alt_24516_stored_24622 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
                        ___frontier_24429_alt_24516_size_24623 = glam_size(__frontier_24429_alt_24516, 0)
                        ___frontier_24429_alt_24516_size_24624 = glam_size(__frontier_24429_alt_24516, 1)
                        __frontier_24429_use_dense_24611 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24429_to_sparse_24625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_to_sparse_24625, __frontier_24429_use_dense_24611, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_91d7211704e4477f9c695c88ac7ed46a(___frontier_24429_alt_24516_stored_24621, ___frontier_24429_alt_24516_stored_24622, ___frontier_24429_alt_24516_size_24623, ___frontier_24429_alt_24516_size_24624, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_use_dense_24611, __frontier_24429_to_sparse_24625)
                        ___frontier_24429_alt_24516_size_24623 = glam_release!(___frontier_24429_alt_24516_size_24623, glam_args)
                        ___frontier_24429_alt_24516_size_24624 = glam_release!(___frontier_24429_alt_24516_size_24624, glam_args)
                        ___frontier_24429_alt_24516_stored_24621 = glam_release!(___frontier_24429_alt_24516_stored_24621, glam_args)
                        ___frontier_24429_alt_24516_stored_24622 = glam_release!(___frontier_24429_alt_24516_stored_24622, glam_args)
                        if __frontier_24429_to_sparse_24625[]
                            __frontier_24429_to_sparse_24625 = glam_release!(__frontier_24429_to_sparse_24625, glam_args)
                            _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                            _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24611, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_73b8430ab53040b9b7360e4afd47ab9f(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_use_dense_24611, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                        else
                            __frontier_24429_to_sparse_24625 = glam_release!(__frontier_24429_to_sparse_24625, glam_args)
                        end
                    else
                        _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                        _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24611, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b40010865725414b9f14bebebd149aef(frontier, G, _unvisited_alt_24468, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24611, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_in_dense_24471, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_24429, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4349cd325b9f43238d5aa74e3ad36fbe(__frontier_24429_use_dense_24611, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_in_dense_24519)
                    __frontier_24429_use_dense_24611 = glam_release!(__frontier_24429_use_dense_24611, glam_args)
                else
                    _push_pull_condition_24451 = glam_release!(_push_pull_condition_24451, glam_args)
                    ___frontier_24429_alt_24516_size_24627 = glam_size(__frontier_24429_alt_24516, 0)
                    ___frontier_24429_alt_24516_size_24628 = glam_size(__frontier_24429_alt_24516, 1)
                    _frontier_stored_24629 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_24468_stored_24630 = glam_dimension_size(_unvisited_alt_24468, 0)
                    __unvisited_alt_24468_stored_24632 = glam_dimension_size(_unvisited_alt_24468, 1)
                    _frontier_stored_24633 = glam_dimension_size(frontier, 1)
                    __frontier_24429_est_24635 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24429_use_dense_24626 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24626, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d6d0289e173049d18cc8c2c062df8441(_frontier_stored_24629, __unvisited_alt_24468_stored_24630, __G_T_24440_stored_24631, __unvisited_alt_24468_stored_24632, _frontier_stored_24633, __G_T_24440_stored_24634, ___frontier_24429_alt_24516_size_24627, ___frontier_24429_alt_24516_size_24628, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_est_24635, __frontier_24429_use_dense_24626)
                    ___frontier_24429_alt_24516_size_24627 = glam_release!(___frontier_24429_alt_24516_size_24627, glam_args)
                    ___frontier_24429_alt_24516_size_24628 = glam_release!(___frontier_24429_alt_24516_size_24628, glam_args)
                    __frontier_24429_est_24635 = glam_release!(__frontier_24429_est_24635, glam_args)
                    __unvisited_alt_24468_stored_24630 = glam_release!(__unvisited_alt_24468_stored_24630, glam_args)
                    __unvisited_alt_24468_stored_24632 = glam_release!(__unvisited_alt_24468_stored_24632, glam_args)
                    _frontier_stored_24629 = glam_release!(_frontier_stored_24629, glam_args)
                    _frontier_stored_24633 = glam_release!(_frontier_stored_24633, glam_args)
                    if __frontier_24429_use_dense_24626[]
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
                        __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
                        __frontier_24429_alt_24516 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_24440, 0), ))
                        ___frontier_24429_alt_24516_nnz_count_24520 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_32656 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_24429_alt_24516_nnz_count_24520_local_32763 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24429_alt_24516_nnz_count_24520, ) = kernel_0e9669fada5e4158b80b284fb2fb123c(frontier, _G_T_24440, _unvisited_alt_24468, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, _short_circuit_32656, ____frontier_24429_alt_24516_nnz_count_24520_local_32763, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_24440, 0))
                        ____frontier_24429_alt_24516_nnz_count_24520_local_32763 = glam_release!(____frontier_24429_alt_24516_nnz_count_24520_local_32763, glam_args)
                        __frontier_24429_use_dense_24626 = glam_release!(__frontier_24429_use_dense_24626, glam_args)
                        _short_circuit_32656 = glam_release!(_short_circuit_32656, glam_args)
                        ___frontier_24429_alt_24516_stored_24636 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
                        ___frontier_24429_alt_24516_stored_24637 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
                        ___frontier_24429_alt_24516_size_24638 = glam_size(__frontier_24429_alt_24516, 0)
                        ___frontier_24429_alt_24516_size_24639 = glam_size(__frontier_24429_alt_24516, 1)
                        __frontier_24429_use_dense_24626 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24429_to_sparse_24640 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_to_sparse_24640, __frontier_24429_use_dense_24626, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_91d7211704e4477f9c695c88ac7ed46a(___frontier_24429_alt_24516_stored_24636, ___frontier_24429_alt_24516_stored_24637, ___frontier_24429_alt_24516_size_24638, ___frontier_24429_alt_24516_size_24639, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_use_dense_24626, __frontier_24429_to_sparse_24640)
                        ___frontier_24429_alt_24516_size_24638 = glam_release!(___frontier_24429_alt_24516_size_24638, glam_args)
                        ___frontier_24429_alt_24516_size_24639 = glam_release!(___frontier_24429_alt_24516_size_24639, glam_args)
                        ___frontier_24429_alt_24516_stored_24636 = glam_release!(___frontier_24429_alt_24516_stored_24636, glam_args)
                        ___frontier_24429_alt_24516_stored_24637 = glam_release!(___frontier_24429_alt_24516_stored_24637, glam_args)
                        if __frontier_24429_to_sparse_24640[]
                            __frontier_24429_to_sparse_24640 = glam_release!(__frontier_24429_to_sparse_24640, glam_args)
                            _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                            _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24626, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_73b8430ab53040b9b7360e4afd47ab9f(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_use_dense_24626, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24429, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                        else
                            __frontier_24429_to_sparse_24640 = glam_release!(__frontier_24429_to_sparse_24640, glam_args)
                        end
                    else
                        _frontier_24429 = glam_release!(_frontier_24429, glam_args)
                        _frontier_24429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_24440, 0), ))
                        _short_circuit_32766 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24626, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6e5a8504e68e42cfa11a8bfec280b339(frontier, _G_T_24440, _unvisited_alt_24468, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_use_dense_24626, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_24429, _short_circuit_32766, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_24440, 0))
                        _short_circuit_32766 = glam_release!(_short_circuit_32766, glam_args)
                    end
                    __frontier_24429_in_dense_24519 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4349cd325b9f43238d5aa74e3ad36fbe(__frontier_24429_use_dense_24626, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24429_in_dense_24519)
                    __frontier_24429_use_dense_24626 = glam_release!(__frontier_24429_use_dense_24626, glam_args)
                end
            end
        end
        __frontier_alt_24452_size_24458 = glam_size(_frontier_alt_24452, 0)
        __frontier_alt_24452_size_24459 = glam_size(_frontier_alt_24452, 1)
        if __frontier_24429_in_dense_24519[]
            __frontier_24429_stored_24460 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 0)
            __frontier_24429_stored_24461 = glam_nnz(__frontier_24429_alt_24516, ___frontier_24429_alt_24516_nnz_count_24520, 1)
            _frontier_est_24462 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_24457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6deab7eb20b941a3a6e99e7091e1cf2f(__frontier_24429_stored_24460, __frontier_24429_stored_24461, __frontier_alt_24452_size_24458, __frontier_alt_24452_size_24459, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_24462, _frontier_use_dense_24457)
            __frontier_24429_stored_24460 = glam_release!(__frontier_24429_stored_24460, glam_args)
            __frontier_24429_stored_24461 = glam_release!(__frontier_24429_stored_24461, glam_args)
            __frontier_alt_24452_size_24458 = glam_release!(__frontier_alt_24452_size_24458, glam_args)
            __frontier_alt_24452_size_24459 = glam_release!(__frontier_alt_24452_size_24459, glam_args)
            _frontier_est_24462 = glam_release!(_frontier_est_24462, glam_args)
            if _frontier_use_dense_24457[]
                __frontier_alt_24452_nnz_count_24456 = glam_release!(__frontier_alt_24452_nnz_count_24456, glam_args)
                _frontier_alt_24452 = glam_release!(_frontier_alt_24452, glam_args)
                _frontier_alt_24452 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                __frontier_alt_24452_nnz_count_24456 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_24452_nnz_count_24456_local_33513 = Finch.Scalar{0, Int64}(0)
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_24452_nnz_count_24456, ) = kernel_09e07a59e1324398abb2bb67d483ffe8(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, ___frontier_alt_24452_nnz_count_24456_local_33513, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                ___frontier_alt_24452_nnz_count_24456_local_33513 = glam_release!(___frontier_alt_24452_nnz_count_24456_local_33513, glam_args)
                _frontier_use_dense_24457 = glam_release!(_frontier_use_dense_24457, glam_args)
                __frontier_alt_24452_stored_24463 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 0)
                __frontier_alt_24452_stored_24464 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 1)
                __frontier_alt_24452_size_24465 = glam_size(_frontier_alt_24452, 0)
                __frontier_alt_24452_size_24466 = glam_size(_frontier_alt_24452, 1)
                _frontier_use_dense_24457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_24467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_to_sparse_24467, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_46276a609dae40aab58853fafdc58e6f(__frontier_alt_24452_stored_24463, __frontier_alt_24452_stored_24464, __frontier_alt_24452_size_24465, __frontier_alt_24452_size_24466, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_24457, _frontier_to_sparse_24467)
                __frontier_alt_24452_size_24465 = glam_release!(__frontier_alt_24452_size_24465, glam_args)
                __frontier_alt_24452_size_24466 = glam_release!(__frontier_alt_24452_size_24466, glam_args)
                __frontier_alt_24452_stored_24463 = glam_release!(__frontier_alt_24452_stored_24463, glam_args)
                __frontier_alt_24452_stored_24464 = glam_release!(__frontier_alt_24452_stored_24464, glam_args)
                if _frontier_to_sparse_24467[]
                    _frontier_to_sparse_24467 = glam_release!(_frontier_to_sparse_24467, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e349364878044f528b9b1decc9fdb58a(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
                else
                    _frontier_to_sparse_24467 = glam_release!(_frontier_to_sparse_24467, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1), ))
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e349364878044f528b9b1decc9fdb58a(__frontier_24429_alt_24516, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_24429_alt_24516, 0), finch_size(__frontier_24429_alt_24516, 1))
            end
        else
            __frontier_24429_stored_24460 = glam_dimension_size(_frontier_24429, 0)
            __frontier_24429_stored_24461 = glam_dimension_size(_frontier_24429, 1)
            _frontier_est_24462 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_24457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6deab7eb20b941a3a6e99e7091e1cf2f(__frontier_24429_stored_24460, __frontier_24429_stored_24461, __frontier_alt_24452_size_24458, __frontier_alt_24452_size_24459, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_24462, _frontier_use_dense_24457)
            __frontier_24429_stored_24460 = glam_release!(__frontier_24429_stored_24460, glam_args)
            __frontier_24429_stored_24461 = glam_release!(__frontier_24429_stored_24461, glam_args)
            __frontier_alt_24452_size_24458 = glam_release!(__frontier_alt_24452_size_24458, glam_args)
            __frontier_alt_24452_size_24459 = glam_release!(__frontier_alt_24452_size_24459, glam_args)
            _frontier_est_24462 = glam_release!(_frontier_est_24462, glam_args)
            if _frontier_use_dense_24457[]
                __frontier_alt_24452_nnz_count_24456 = glam_release!(__frontier_alt_24452_nnz_count_24456, glam_args)
                _frontier_alt_24452 = glam_release!(_frontier_alt_24452, glam_args)
                _frontier_alt_24452 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_24429, 0), finch_size(_frontier_24429, 1), ))
                __frontier_alt_24452_nnz_count_24456 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_24452_nnz_count_24456_local_34057 = Finch.Scalar{0, Int64}(0)
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_24452_nnz_count_24456, ) = kernel_c88f1be52bd44f4bb5887147b5c8b617(_frontier_24429, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, ___frontier_alt_24452_nnz_count_24456_local_34057, finch_size(_frontier_24429, 0), finch_size(_frontier_24429, 1))
                ___frontier_alt_24452_nnz_count_24456_local_34057 = glam_release!(___frontier_alt_24452_nnz_count_24456_local_34057, glam_args)
                _frontier_use_dense_24457 = glam_release!(_frontier_use_dense_24457, glam_args)
                __frontier_alt_24452_stored_24463 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 0)
                __frontier_alt_24452_stored_24464 = glam_nnz(_frontier_alt_24452, __frontier_alt_24452_nnz_count_24456, 1)
                __frontier_alt_24452_size_24465 = glam_size(_frontier_alt_24452, 0)
                __frontier_alt_24452_size_24466 = glam_size(_frontier_alt_24452, 1)
                _frontier_use_dense_24457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_24467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_to_sparse_24467, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_46276a609dae40aab58853fafdc58e6f(__frontier_alt_24452_stored_24463, __frontier_alt_24452_stored_24464, __frontier_alt_24452_size_24465, __frontier_alt_24452_size_24466, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_24457, _frontier_to_sparse_24467)
                __frontier_alt_24452_size_24465 = glam_release!(__frontier_alt_24452_size_24465, glam_args)
                __frontier_alt_24452_size_24466 = glam_release!(__frontier_alt_24452_size_24466, glam_args)
                __frontier_alt_24452_stored_24463 = glam_release!(__frontier_alt_24452_stored_24463, glam_args)
                __frontier_alt_24452_stored_24464 = glam_release!(__frontier_alt_24452_stored_24464, glam_args)
                if _frontier_to_sparse_24467[]
                    _frontier_to_sparse_24467 = glam_release!(_frontier_to_sparse_24467, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1), ))
                    (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5a44d228866b44d98cb12c6652478f82(_frontier_alt_24452, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1))
                else
                    _frontier_to_sparse_24467 = glam_release!(_frontier_to_sparse_24467, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_24429, 0), finch_size(_frontier_24429, 1), ))
                (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ab79748d402040749b1f04ba80a24def(_frontier_24429, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_alt_24452, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_24429, 0), finch_size(_frontier_24429, 1))
            end
        end
        _frontier_in_dense_24455 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _frontier_use_dense_24457, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4714175d7131402d8293ccc29e6bd988(_frontier_use_dense_24457, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_24455)
        if _frontier_use_dense_24457[]
            _frontier_use_dense_24457 = glam_release!(_frontier_use_dense_24457, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_34490 = Finch.Scalar{false, Bool}(false)
            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_7e031e5b53904875851f883a334e7b0d(_frontier_alt_24452, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_34490, finch_size(_frontier_alt_24452, 0), finch_size(_frontier_alt_24452, 1))
            _nonempty_local_34490 = glam_release!(_nonempty_local_34490, glam_args)
        else
            _frontier_use_dense_24457 = glam_release!(_frontier_use_dense_24457, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_34600 = Finch.Scalar{false, Bool}(false)
            (__G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_281cad14bd1149589e5bd4e27a814b84(frontier, __G_T_24440_stored_24447, __G_T_24440_stored_24448, __G_T_24440_stored_24541, __G_T_24440_stored_24544, __G_T_24440_stored_24571, __G_T_24440_stored_24574, __G_T_24440_stored_24601, __G_T_24440_stored_24604, __G_T_24440_stored_24631, __G_T_24440_stored_24634, __frontier_24429_alt_24516, __frontier_24429_in_dense_24519, _G_T_24440, _G_stored_24444, _G_stored_24445, _G_stored_24527, _G_stored_24528, _G_stored_24557, _G_stored_24558, _G_stored_24587, _G_stored_24588, _G_stored_24617, _G_stored_24618, _frontier_24429, _frontier_alt_24452, _frontier_in_dense_24455, _unvisited_alt_24468, _unvisited_in_dense_24471, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_34600, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_34600 = glam_release!(_nonempty_local_34600, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_24429_alt_24516_nnz_count_24520 = glam_release!(___frontier_24429_alt_24516_nnz_count_24520, glam_args)
    __G_T_24440_stored_24447 = glam_release!(__G_T_24440_stored_24447, glam_args)
    __G_T_24440_stored_24448 = glam_release!(__G_T_24440_stored_24448, glam_args)
    __G_T_24440_stored_24541 = glam_release!(__G_T_24440_stored_24541, glam_args)
    __G_T_24440_stored_24544 = glam_release!(__G_T_24440_stored_24544, glam_args)
    __G_T_24440_stored_24571 = glam_release!(__G_T_24440_stored_24571, glam_args)
    __G_T_24440_stored_24574 = glam_release!(__G_T_24440_stored_24574, glam_args)
    __G_T_24440_stored_24601 = glam_release!(__G_T_24440_stored_24601, glam_args)
    __G_T_24440_stored_24604 = glam_release!(__G_T_24440_stored_24604, glam_args)
    __G_T_24440_stored_24631 = glam_release!(__G_T_24440_stored_24631, glam_args)
    __G_T_24440_stored_24634 = glam_release!(__G_T_24440_stored_24634, glam_args)
    __frontier_24429_alt_24516 = glam_release!(__frontier_24429_alt_24516, glam_args)
    __frontier_alt_24452_nnz_count_24456 = glam_release!(__frontier_alt_24452_nnz_count_24456, glam_args)
    _G_T_24440 = glam_release!(_G_T_24440, glam_args)
    _G_stored_24444 = glam_release!(_G_stored_24444, glam_args)
    _G_stored_24445 = glam_release!(_G_stored_24445, glam_args)
    _G_stored_24527 = glam_release!(_G_stored_24527, glam_args)
    _G_stored_24528 = glam_release!(_G_stored_24528, glam_args)
    _G_stored_24557 = glam_release!(_G_stored_24557, glam_args)
    _G_stored_24558 = glam_release!(_G_stored_24558, glam_args)
    _G_stored_24587 = glam_release!(_G_stored_24587, glam_args)
    _G_stored_24588 = glam_release!(_G_stored_24588, glam_args)
    _G_stored_24617 = glam_release!(_G_stored_24617, glam_args)
    _G_stored_24618 = glam_release!(_G_stored_24618, glam_args)
    _frontier_24429 = glam_release!(_frontier_24429, glam_args)
    _frontier_alt_24452 = glam_release!(_frontier_alt_24452, glam_args)
    _unvisited_alt_24468 = glam_release!(_unvisited_alt_24468, glam_args)
    _unvisited_nnz_count_24472 = glam_release!(_unvisited_nnz_count_24472, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_24455[]
        _frontier_in_dense_24455 = glam_release!(_frontier_in_dense_24455, glam_args)
    else
        _frontier_in_dense_24455 = glam_release!(_frontier_in_dense_24455, glam_args)
    end
    _unvisited_in_alt_24515 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_24429_in_dense_24519, _unvisited_in_alt_24515, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3911e7c8d5a640ff82c15cc973a8d812(_unvisited_in_dense_24471, __frontier_24429_in_dense_24519, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_24515)
    _unvisited_in_dense_24471 = glam_release!(_unvisited_in_dense_24471, glam_args)
    if _unvisited_in_alt_24515[]
        _unvisited_in_alt_24515 = glam_release!(_unvisited_in_alt_24515, glam_args)
    else
        _unvisited_in_alt_24515 = glam_release!(_unvisited_in_alt_24515, glam_args)
    end
    if __frontier_24429_in_dense_24519[]
        __frontier_24429_in_dense_24519 = glam_release!(__frontier_24429_in_dense_24519, glam_args)
    else
        __frontier_24429_in_dense_24519 = glam_release!(__frontier_24429_in_dense_24519, glam_args)
    end
    _condition_24437 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_24437, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0ff230d1327548bd90f657e92a6ca60a(bc_update, d, G, H, W, nS0, paths, upd, _condition_24437, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_24642 = glam_size(W, 0)
    _init_arg_24643 = glam_size(W, 1)
    _W_alt_24641 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24642[]) * Int(_init_arg_24643[]))), Int(_init_arg_24643[])), Int(_init_arg_24642[])))
    _init_arg_24642 = glam_release!(_init_arg_24642, glam_args)
    _init_arg_24643 = glam_release!(_init_arg_24643, glam_args)
    __W_alt_24641_nnz_count_24645 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_24641_nnz_count_24645 = glam_release!(__W_alt_24641_nnz_count_24645, glam_args)
    _W_in_dense_24644 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_24641, _W_in_dense_24644, _condition_24437, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_2cb1746d6f97411f8f0a94fd6b29c75a(_W_alt_24641, _condition_24437, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_24644)
    _init_arg_24658 = glam_size(upd, 0)
    _init_arg_24659 = glam_size(upd, 1)
    _upd_alt_24657 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24658[]) * Int(_init_arg_24659[]))), Int(_init_arg_24659[])), Int(_init_arg_24658[])))
    _init_arg_24658 = glam_release!(_init_arg_24658, glam_args)
    _init_arg_24659 = glam_release!(_init_arg_24659, glam_args)
    __upd_alt_24657_nnz_count_24661 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_24657_nnz_count_24661 = glam_release!(__upd_alt_24657_nnz_count_24661, glam_args)
    _upd_in_dense_24660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_24641, _W_in_dense_24644, _condition_24437, _upd_alt_24657, _upd_in_dense_24660, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a86cb0326bea4812a33b090cc0a88551(_W_alt_24641, _W_in_dense_24644, _condition_24437, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_24660)
    while _condition_24437[]
        _condition_24437 = glam_release!(_condition_24437, glam_args)
        _H_size_24424 = glam_size(H, 1)
        _W_in_dense_24644 = glam_release!(_W_in_dense_24644, glam_args)
        _upd_in_dense_24660 = glam_release!(_upd_in_dense_24660, glam_args)
        _H_size_24425 = glam_size(H, 2)
        _H_slice_24423 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_24425[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_24424[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_24424[])))
        _init_arg_24438 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_24438_local_34800 = Finch.Scalar{0, Int64}(0)
        (_H_size_24424, _H_size_24425, _H_slice_24423, _W_alt_24641, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_39848cf38dbe45feaf414e097ba3ee9a(d, _H_slice_24423, H, _H_size_24424, _H_size_24425, _W_alt_24641, _upd_alt_24657, G, W, bc_update, nS0, paths, upd, _init_arg_24438, __init_arg_24438_local_34800, finch_size(H, 1), finch_size(H, 2))
        __init_arg_24438_local_34800 = glam_release!(__init_arg_24438_local_34800, glam_args)
        _init_arg_24438 = glam_release!(_init_arg_24438, glam_args)
        __W_alt_24641_size_24647 = glam_size(_W_alt_24641, 0)
        __W_alt_24641_size_24648 = glam_size(_W_alt_24641, 1)
        __H_slice_24423_stored_24649 = glam_dimension_size(_H_slice_24423, 0)
        __H_slice_24423_stored_24650 = glam_dimension_size(_H_slice_24423, 1)
        _W_est_24651 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_24646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_24424, _H_size_24425, _H_slice_24423, _W_alt_24641, _W_use_dense_24646, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4536e169b44a4dd0bfe0330af79ecefc(__H_slice_24423_stored_24649, __H_slice_24423_stored_24650, __W_alt_24641_size_24647, __W_alt_24641_size_24648, _H_size_24424, _H_size_24425, _H_slice_24423, _W_alt_24641, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _W_est_24651, _W_use_dense_24646)
        __H_slice_24423_stored_24649 = glam_release!(__H_slice_24423_stored_24649, glam_args)
        __H_slice_24423_stored_24650 = glam_release!(__H_slice_24423_stored_24650, glam_args)
        __W_alt_24641_size_24647 = glam_release!(__W_alt_24641_size_24647, glam_args)
        __W_alt_24641_size_24648 = glam_release!(__W_alt_24641_size_24648, glam_args)
        _W_est_24651 = glam_release!(_W_est_24651, glam_args)
        if _W_use_dense_24646[]
            _W_alt_24641 = glam_release!(_W_alt_24641, glam_args)
            _W_alt_24641 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24423, 0), finch_size(_H_slice_24423, 1), ))
            __W_alt_24641_nnz_count_24645 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_24641_nnz_count_24645_local_34909 = Finch.Scalar{0, Int64}(0)
            (_H_size_24424, _H_size_24425, _W_alt_24641, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_24641_nnz_count_24645, ) = kernel_644158b05820401da9487255c9c856fa(_H_slice_24423, bc_update, paths, _H_size_24424, _H_size_24425, _upd_alt_24657, G, H, W, d, nS0, upd, _W_alt_24641, __W_alt_24641_nnz_count_24645, ___W_alt_24641_nnz_count_24645_local_34909, finch_size(_H_slice_24423, 0), finch_size(_H_slice_24423, 1))
            ___W_alt_24641_nnz_count_24645_local_34909 = glam_release!(___W_alt_24641_nnz_count_24645_local_34909, glam_args)
            _H_slice_24423 = glam_release!(_H_slice_24423, glam_args)
            _W_use_dense_24646 = glam_release!(_W_use_dense_24646, glam_args)
            __W_alt_24641_stored_24652 = glam_nnz(_W_alt_24641, __W_alt_24641_nnz_count_24645, 0)
            __W_alt_24641_stored_24653 = glam_nnz(_W_alt_24641, __W_alt_24641_nnz_count_24645, 1)
            __W_alt_24641_nnz_count_24645 = glam_release!(__W_alt_24641_nnz_count_24645, glam_args)
            __W_alt_24641_size_24654 = glam_size(_W_alt_24641, 0)
            __W_alt_24641_size_24655 = glam_size(_W_alt_24641, 1)
            _W_use_dense_24646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_24656 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_24424, _H_size_24425, _W_alt_24641, _W_to_sparse_24656, _W_use_dense_24646, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5afb859ddd274ed5917b8ba18af39268(__W_alt_24641_stored_24652, __W_alt_24641_stored_24653, __W_alt_24641_size_24654, __W_alt_24641_size_24655, _H_size_24424, _H_size_24425, _W_alt_24641, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_24646, _W_to_sparse_24656)
            __W_alt_24641_size_24654 = glam_release!(__W_alt_24641_size_24654, glam_args)
            __W_alt_24641_size_24655 = glam_release!(__W_alt_24641_size_24655, glam_args)
            __W_alt_24641_stored_24652 = glam_release!(__W_alt_24641_stored_24652, glam_args)
            __W_alt_24641_stored_24653 = glam_release!(__W_alt_24641_stored_24653, glam_args)
            if _W_to_sparse_24656[]
                _W_to_sparse_24656 = glam_release!(_W_to_sparse_24656, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_24641, 0), finch_size(_W_alt_24641, 1), ))
                (_H_size_24424, _H_size_24425, _W_alt_24641, _W_use_dense_24646, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_84c7e16785724c45be12e69581f08405(_W_alt_24641, _H_size_24424, _H_size_24425, _W_use_dense_24646, _upd_alt_24657, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_24641, 0), finch_size(_W_alt_24641, 1))
            else
                _W_to_sparse_24656 = glam_release!(_W_to_sparse_24656, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24423, 0), finch_size(_H_slice_24423, 1), ))
            (_H_size_24424, _H_size_24425, _W_alt_24641, _W_use_dense_24646, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_869c39722a4e474a8902191c99524e7f(_H_slice_24423, bc_update, paths, _H_size_24424, _H_size_24425, _W_alt_24641, _W_use_dense_24646, _upd_alt_24657, G, H, d, nS0, upd, W, finch_size(_H_slice_24423, 0), finch_size(_H_slice_24423, 1))
            _H_slice_24423 = glam_release!(_H_slice_24423, glam_args)
        end
        _W_in_dense_24644 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_24424, _H_size_24425, _W_alt_24641, _W_in_dense_24644, _W_use_dense_24646, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d33b0f8d41014c97857a6034d116f20a(_W_use_dense_24646, _H_size_24424, _H_size_24425, _W_alt_24641, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_24644)
        _H_slice_24426 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_24425[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_24424[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_24424[])))
        _H_size_24424 = glam_release!(_H_size_24424, glam_args)
        _H_size_24425 = glam_release!(_H_size_24425, glam_args)
        _init_arg_24439 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_24439_local_35153 = Finch.Scalar{0, Int64}(0)
        (_H_slice_24426, _W_alt_24641, _W_in_dense_24644, _W_use_dense_24646, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d50d14cbda324e33bf88252b0ca96afe(d, _H_slice_24426, H, _W_alt_24641, _W_in_dense_24644, _W_use_dense_24646, _upd_alt_24657, G, W, bc_update, nS0, paths, upd, _init_arg_24439, __init_arg_24439_local_35153, finch_size(H, 1), finch_size(H, 2))
        __init_arg_24439_local_35153 = glam_release!(__init_arg_24439_local_35153, glam_args)
        _init_arg_24439 = glam_release!(_init_arg_24439, glam_args)
        if _W_use_dense_24646[]
            _W_use_dense_24646 = glam_release!(_W_use_dense_24646, glam_args)
            __upd_alt_24657_size_24663 = glam_size(_upd_alt_24657, 0)
            __upd_alt_24657_size_24664 = glam_size(_upd_alt_24657, 1)
            __H_slice_24426_stored_24665 = glam_dimension_size(_H_slice_24426, 0)
            __H_slice_24426_stored_24666 = glam_dimension_size(_H_slice_24426, 1)
            _upd_est_24667 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_24662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_24426, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_use_dense_24662, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f9033088fb2c4b8e80c89567e973435b(__H_slice_24426_stored_24665, __H_slice_24426_stored_24666, __upd_alt_24657_size_24663, __upd_alt_24657_size_24664, _H_slice_24426, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_24667, _upd_use_dense_24662)
            __H_slice_24426_stored_24665 = glam_release!(__H_slice_24426_stored_24665, glam_args)
            __H_slice_24426_stored_24666 = glam_release!(__H_slice_24426_stored_24666, glam_args)
            __upd_alt_24657_size_24663 = glam_release!(__upd_alt_24657_size_24663, glam_args)
            __upd_alt_24657_size_24664 = glam_release!(__upd_alt_24657_size_24664, glam_args)
            _upd_est_24667 = glam_release!(_upd_est_24667, glam_args)
            if _upd_use_dense_24662[]
                _upd_alt_24657 = glam_release!(_upd_alt_24657, glam_args)
                _upd_alt_24657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24426, 0), finch_size(_H_slice_24426, 1), ))
                __upd_alt_24657_nnz_count_24661 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_24657_nnz_count_24661_local_35261 = Finch.Scalar{0, Int64}(0)
                (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_24657_nnz_count_24661, ) = kernel_0d716989a41a48adb4832a20fcb8719a(_H_slice_24426, G, _W_alt_24641, _W_in_dense_24644, H, W, bc_update, d, nS0, paths, upd, _upd_alt_24657, __upd_alt_24657_nnz_count_24661, ___upd_alt_24657_nnz_count_24661_local_35261, finch_size(_H_slice_24426, 0), finch_size(_H_slice_24426, 1), finch_size(G, 1))
                ___upd_alt_24657_nnz_count_24661_local_35261 = glam_release!(___upd_alt_24657_nnz_count_24661_local_35261, glam_args)
                _H_slice_24426 = glam_release!(_H_slice_24426, glam_args)
                _upd_use_dense_24662 = glam_release!(_upd_use_dense_24662, glam_args)
                __upd_alt_24657_stored_24668 = glam_nnz(_upd_alt_24657, __upd_alt_24657_nnz_count_24661, 0)
                __upd_alt_24657_stored_24669 = glam_nnz(_upd_alt_24657, __upd_alt_24657_nnz_count_24661, 1)
                __upd_alt_24657_nnz_count_24661 = glam_release!(__upd_alt_24657_nnz_count_24661, glam_args)
                __upd_alt_24657_size_24670 = glam_size(_upd_alt_24657, 0)
                __upd_alt_24657_size_24671 = glam_size(_upd_alt_24657, 1)
                _upd_use_dense_24662 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_24672 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_to_sparse_24672, _upd_use_dense_24662, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f83f1d9390d24207aa2e03c3f9688d1f(__upd_alt_24657_stored_24668, __upd_alt_24657_stored_24669, __upd_alt_24657_size_24670, __upd_alt_24657_size_24671, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_24662, _upd_to_sparse_24672)
                __upd_alt_24657_size_24670 = glam_release!(__upd_alt_24657_size_24670, glam_args)
                __upd_alt_24657_size_24671 = glam_release!(__upd_alt_24657_size_24671, glam_args)
                __upd_alt_24657_stored_24668 = glam_release!(__upd_alt_24657_stored_24668, glam_args)
                __upd_alt_24657_stored_24669 = glam_release!(__upd_alt_24657_stored_24669, glam_args)
                if _upd_to_sparse_24672[]
                    _upd_to_sparse_24672 = glam_release!(_upd_to_sparse_24672, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_24657, 0), finch_size(_upd_alt_24657, 1), ))
                    (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_use_dense_24662, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1f2ca9cdbc294b41bd24ec55a950e280(_upd_alt_24657, _W_alt_24641, _W_in_dense_24644, _upd_use_dense_24662, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_24657, 0), finch_size(_upd_alt_24657, 1))
                else
                    _upd_to_sparse_24672 = glam_release!(_upd_to_sparse_24672, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24426, 0), finch_size(_H_slice_24426, 1), ))
                (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_use_dense_24662, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3385d574ab89475094208929756e250a(_H_slice_24426, G, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_use_dense_24662, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_24426, 0), finch_size(_H_slice_24426, 1), finch_size(G, 1))
                _H_slice_24426 = glam_release!(_H_slice_24426, glam_args)
            end
            _upd_in_dense_24660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_in_dense_24660, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ea8e3cf49173461abab6c4098e76caac(_upd_use_dense_24662, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_24660)
            _upd_use_dense_24662 = glam_release!(_upd_use_dense_24662, glam_args)
        else
            _W_use_dense_24646 = glam_release!(_W_use_dense_24646, glam_args)
            __upd_alt_24657_size_24674 = glam_size(_upd_alt_24657, 0)
            __upd_alt_24657_size_24675 = glam_size(_upd_alt_24657, 1)
            __H_slice_24426_stored_24676 = glam_dimension_size(_H_slice_24426, 0)
            __H_slice_24426_stored_24677 = glam_dimension_size(_H_slice_24426, 1)
            _upd_est_24678 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_24673 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_24426, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_use_dense_24673, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f9033088fb2c4b8e80c89567e973435b(__H_slice_24426_stored_24676, __H_slice_24426_stored_24677, __upd_alt_24657_size_24674, __upd_alt_24657_size_24675, _H_slice_24426, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_24678, _upd_use_dense_24673)
            __H_slice_24426_stored_24676 = glam_release!(__H_slice_24426_stored_24676, glam_args)
            __H_slice_24426_stored_24677 = glam_release!(__H_slice_24426_stored_24677, glam_args)
            __upd_alt_24657_size_24674 = glam_release!(__upd_alt_24657_size_24674, glam_args)
            __upd_alt_24657_size_24675 = glam_release!(__upd_alt_24657_size_24675, glam_args)
            _upd_est_24678 = glam_release!(_upd_est_24678, glam_args)
            if _upd_use_dense_24673[]
                _upd_alt_24657 = glam_release!(_upd_alt_24657, glam_args)
                _upd_alt_24657 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24426, 0), finch_size(_H_slice_24426, 1), ))
                __upd_alt_24657_nnz_count_24661 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_24657_nnz_count_24661_local_35554 = Finch.Scalar{0, Int64}(0)
                (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_24657_nnz_count_24661, ) = kernel_19e29d2e15494cac8b3c5f895ffc2aee(_H_slice_24426, G, W, _W_alt_24641, _W_in_dense_24644, H, bc_update, d, nS0, paths, upd, _upd_alt_24657, __upd_alt_24657_nnz_count_24661, ___upd_alt_24657_nnz_count_24661_local_35554, finch_size(_H_slice_24426, 0), finch_size(_H_slice_24426, 1), finch_size(G, 1))
                ___upd_alt_24657_nnz_count_24661_local_35554 = glam_release!(___upd_alt_24657_nnz_count_24661_local_35554, glam_args)
                _H_slice_24426 = glam_release!(_H_slice_24426, glam_args)
                _upd_use_dense_24673 = glam_release!(_upd_use_dense_24673, glam_args)
                __upd_alt_24657_stored_24679 = glam_nnz(_upd_alt_24657, __upd_alt_24657_nnz_count_24661, 0)
                __upd_alt_24657_stored_24680 = glam_nnz(_upd_alt_24657, __upd_alt_24657_nnz_count_24661, 1)
                __upd_alt_24657_nnz_count_24661 = glam_release!(__upd_alt_24657_nnz_count_24661, glam_args)
                __upd_alt_24657_size_24681 = glam_size(_upd_alt_24657, 0)
                __upd_alt_24657_size_24682 = glam_size(_upd_alt_24657, 1)
                _upd_use_dense_24673 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_24683 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_to_sparse_24683, _upd_use_dense_24673, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f83f1d9390d24207aa2e03c3f9688d1f(__upd_alt_24657_stored_24679, __upd_alt_24657_stored_24680, __upd_alt_24657_size_24681, __upd_alt_24657_size_24682, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_24673, _upd_to_sparse_24683)
                __upd_alt_24657_size_24681 = glam_release!(__upd_alt_24657_size_24681, glam_args)
                __upd_alt_24657_size_24682 = glam_release!(__upd_alt_24657_size_24682, glam_args)
                __upd_alt_24657_stored_24679 = glam_release!(__upd_alt_24657_stored_24679, glam_args)
                __upd_alt_24657_stored_24680 = glam_release!(__upd_alt_24657_stored_24680, glam_args)
                if _upd_to_sparse_24683[]
                    _upd_to_sparse_24683 = glam_release!(_upd_to_sparse_24683, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_24657, 0), finch_size(_upd_alt_24657, 1), ))
                    (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_use_dense_24673, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1f2ca9cdbc294b41bd24ec55a950e280(_upd_alt_24657, _W_alt_24641, _W_in_dense_24644, _upd_use_dense_24673, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_24657, 0), finch_size(_upd_alt_24657, 1))
                else
                    _upd_to_sparse_24683 = glam_release!(_upd_to_sparse_24683, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24426, 0), finch_size(_H_slice_24426, 1), ))
                (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_use_dense_24673, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_89fb48e4a47d486daca2912ea15c538b(_H_slice_24426, G, W, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_use_dense_24673, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_24426, 0), finch_size(_H_slice_24426, 1), finch_size(G, 1))
                _H_slice_24426 = glam_release!(_H_slice_24426, glam_args)
            end
            _upd_in_dense_24660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_in_dense_24660, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ea8e3cf49173461abab6c4098e76caac(_upd_use_dense_24673, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_24660)
            _upd_use_dense_24673 = glam_release!(_upd_use_dense_24673, glam_args)
        end
        if _upd_in_dense_24660[]
            (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_in_dense_24660, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_afdc6a7581a3428f8401318f46655edd(bc_update, _upd_alt_24657, paths, _W_alt_24641, _W_in_dense_24644, _upd_in_dense_24660, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_in_dense_24660, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_89907412c79d496d86b2f5b774c686e0(bc_update, upd, paths, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_in_dense_24660, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_24434 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_24437 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_24641, _W_in_dense_24644, _condition_24437, _upd_alt_24657, _upd_in_dense_24660, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a53a63f8ff214fb5a2f9bcca3b423f13(d, _W_alt_24641, _W_in_dense_24644, _upd_alt_24657, _upd_in_dense_24660, G, H, W, bc_update, nS0, paths, upd, _d_24434, _condition_24437)
    end
    _condition_24437 = glam_release!(_condition_24437, glam_args)
    _W_alt_24641 = glam_release!(_W_alt_24641, glam_args)
    _upd_alt_24657 = glam_release!(_upd_alt_24657, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_24644[]
        _W_in_dense_24644 = glam_release!(_W_in_dense_24644, glam_args)
    else
        _W_in_dense_24644 = glam_release!(_W_in_dense_24644, glam_args)
    end
    if _upd_in_dense_24660[]
        _upd_in_dense_24660 = glam_release!(_upd_in_dense_24660, glam_args)
    else
        _upd_in_dense_24660 = glam_release!(_upd_in_dense_24660, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_24432 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_35888 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_60f85472692c4ec7ad1e085bdd89a877(bc_update, nS0, centrality, _centrality_24432, _nS0_local_35888, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_35888 = glam_release!(_nS0_local_35888, glam_args)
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
