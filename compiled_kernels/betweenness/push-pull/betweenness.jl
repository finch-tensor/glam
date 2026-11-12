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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#21664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#21664_local#21927 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#21664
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
    Finch.@finch_kernel function kernel_684cab188f944274bf977598a70f7ea9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21647 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, #G_T#21631, #G_stored#21636, #frontier#21620, #frontier_alt#21644, #frontier_in_dense#21647, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0dda3d856d364bb0a0460cf047663d3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 2
# arguments: ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21647 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, #G_T#21631, #G_stored#21636, #frontier#21620, #frontier_alt#21644, #frontier_in_dense#21647, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_de1e1829446c41bd833b6cc19019d28e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 3
# arguments: ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21647 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #frontier#21620, #frontier_alt#21644, #frontier_in_dense#21647, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a108911d40ac47ad940ae4c107224e32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21647 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_in_dense#21647, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_61a0b91f5bbb45879cd5fb9d052210ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#21627 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#21627_local#22285 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f789d2edf9bc4ad1b50d6acba2bc2877(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#21668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21666 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21667 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#21670 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7de9c2dae76146b9981b441244092535(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#21664 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#22546 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#22546_local#22632 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#21664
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
    Finch.@finch_kernel function kernel_877e3dba7f5f45d8b967786c5fdb53ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#21671 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21672 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21673 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21674 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21675 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_to_sparse#21675, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c3a0611168224a2ea1a78690b9fa244b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f0c5b9e9865a4e3185bd028532cd8da6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1ecfe81c005a441980dba145ab9609d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#21660_stored#21678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21660_stored#21679 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21676 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21677 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#21680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7de9c2dae76146b9981b441244092535

# block kernel 12
# arguments: #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#21664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#21664_local#23056 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#21664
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
    Finch.@finch_kernel function kernel_d8b909f06dc2455094b65f0f0e072b28(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#21681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21683 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21684 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21685 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_to_sparse#21685, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c3a0611168224a2ea1a78690b9fa244b

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f0c5b9e9865a4e3185bd028532cd8da6

# block kernel 15
# arguments: #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_030a0ba5e85847d1a0ed65b98a023c6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#21665 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, #unvisited_use_dense#21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c19a18cf5f814b9e9a7d5638b2d67185(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 17
# arguments: #frontier_stored#21632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#21634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#21635 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_size#21638 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#21640 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#21641 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #push_pull_condition#21643, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_63e27bf7ce3544848e879ae38b4868c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 18
# arguments: ##frontier_alt#21644_size#21716 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#21717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_size#21718 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#21719 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21721 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21714 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21715 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_est#21722 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21713 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21713, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f93e8e83dd524f3fad2aa6bf6c6394ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 19
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21620_alt#21708_nnz_count#21712 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#21620_alt#21708_nnz_count#21712_local#23592 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21620_alt#21708_nnz_count#21712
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
    Finch.@finch_kernel function kernel_54b00ebd2a62434d898309ab33fdbe35(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#21620_alt#21708_stored#21723 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_stored#21724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21725 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21726 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21713 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_to_sparse#21727 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_to_sparse#21727, ##frontier#21620_use_dense#21713, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a8eb7595cda448a694af028808ea4dd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

# block kernel 21
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21713 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21713, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_75359536a8834c0eb7e5b6a0ec710189(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21713 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21713, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2e13a5999e534e7ca31d833bf1c8b162(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#21620_use_dense#21713 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2ed6adc697f64df4ae656b9447fd7400(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 24
# arguments: ##frontier_alt#21644_size#21731 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#21732 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_size#21733 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#21734 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_size#21735 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21729 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21730 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_est#21737 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21728 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21728, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ed3cde1dd7b04f398b9496319b8716be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 25
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21620_alt#21708_nnz_count#21712 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#24033 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#21620_alt#21708_nnz_count#21712_local#24120 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21620_alt#21708_nnz_count#21712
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
    Finch.@finch_kernel function kernel_c94fff487052481c9d3edb1865bb5b37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#21620_alt#21708_stored#21738 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_stored#21739 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21740 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21741 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21728 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_to_sparse#21742 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_to_sparse#21742, ##frontier#21620_use_dense#21728, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a8eb7595cda448a694af028808ea4dd6

# block kernel 27
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21728, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75359536a8834c0eb7e5b6a0ec710189

# block kernel 28
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21728 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#24123 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21728, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2c73edafd01e453d8204c30c72b682b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#21620_use_dense#21728 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed6adc697f64df4ae656b9447fd7400

# block kernel 30
# arguments: #frontier_stored#21632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#21634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#21635 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_size#21638 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#21640 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#21641 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #push_pull_condition#21643, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_63e27bf7ce3544848e879ae38b4868c1

# block kernel 31
# arguments: ##frontier_alt#21644_size#21746 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#21660_size#21747 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21644_size#21748 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#21749 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21660_stored#21751 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21744 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21745 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_est#21752 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21743 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21743, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d9cc720d4dc3448db2a6bfa8b0058eff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 32
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21620_alt#21708_nnz_count#21712 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#21620_alt#21708_nnz_count#21712_local#24749 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21620_alt#21708_nnz_count#21712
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
    Finch.@finch_kernel function kernel_9f1d3d8680804011b0b894f4b12523e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#21620_alt#21708_stored#21753 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_stored#21754 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21755 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21756 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21743 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_to_sparse#21757 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_to_sparse#21757, ##frontier#21620_use_dense#21743, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a8eb7595cda448a694af028808ea4dd6

# block kernel 34
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21743, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75359536a8834c0eb7e5b6a0ec710189

# block kernel 35
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21743 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21743, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e5895117c8244615ba9d8f7986196b10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#21620_use_dense#21743 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed6adc697f64df4ae656b9447fd7400

# block kernel 37
# arguments: ##frontier_alt#21644_size#21761 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#21660_size#21762 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_size#21763 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#21660_stored#21764 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_size#21765 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21759 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21760 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_est#21767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21758 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21758, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6ced97160b1447aababc85102e6e4adb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 38
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21620_alt#21708_nnz_count#21712 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#25190 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#21620_alt#21708_nnz_count#21712_local#25277 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21620_alt#21708_nnz_count#21712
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
    Finch.@finch_kernel function kernel_4f4025733c524bccaa9bb2e4818d93a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#21620_alt#21708_stored#21768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_stored#21769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21770 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21771 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21758 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_to_sparse#21772 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_to_sparse#21772, ##frontier#21620_use_dense#21758, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a8eb7595cda448a694af028808ea4dd6

# block kernel 40
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21758, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75359536a8834c0eb7e5b6a0ec710189

# block kernel 41
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21758 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#25280 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21758, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ea32c04844da440d9d3eff668189c977(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#21620_use_dense#21758 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed6adc697f64df4ae656b9447fd7400

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#21627 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#21627_local#22373 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_12c46d8e855844a4987a13a360aa1733(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#21689 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21690 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21687 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21688 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#21691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7de9c2dae76146b9981b441244092535

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#21664 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#25794 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#25794_local#25880 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#21664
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
    Finch.@finch_kernel function kernel_831d04af8b70440bb6219676607f655a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#21692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21694 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21695 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21696 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_to_sparse#21696, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c3a0611168224a2ea1a78690b9fa244b

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f0c5b9e9865a4e3185bd028532cd8da6

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2414ee8a11dc440eaeecc614233dc3e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#21660_stored#21699 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21660_stored#21700 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21697 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21698 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#21701 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7de9c2dae76146b9981b441244092535

# block kernel 50
# arguments: #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#21664 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#21664_local#26304 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#21664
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
    Finch.@finch_kernel function kernel_6bbf49ba4cf24cfdaac13712adcd3184(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#21702 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21703 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#21704 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#21705 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#21706 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_to_sparse#21706, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c3a0611168224a2ea1a78690b9fa244b

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f0c5b9e9865a4e3185bd028532cd8da6

# block kernel 53
# arguments: #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0fa82528186d42698fed7159b4aa35bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21,v1,v22,v23,v24,v25
    end
end)

# block kernel 54
# arguments: #unvisited_use_dense#21686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, #unvisited_use_dense#21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c19a18cf5f814b9e9a7d5638b2d67185

# block kernel 55
# arguments: #frontier_stored#21632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#21634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#21635 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_size#21638 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#21640 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#21641 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #push_pull_condition#21643, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_63e27bf7ce3544848e879ae38b4868c1

# block kernel 56
# arguments: #frontier_stored#21776 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21777 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#21778 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#21779 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21781 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21774 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21775 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_est#21782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21773, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_61fa8ce749254757a9c29daeb2f2f76f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21620_alt#21708_nnz_count#21712 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#21620_alt#21708_nnz_count#21712_local#26840 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21620_alt#21708_nnz_count#21712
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
    Finch.@finch_kernel function kernel_f1af165e72f34e49a64f735400523c7b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#21620_alt#21708_stored#21783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_stored#21784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21785 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21786 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21773 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_to_sparse#21787 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_to_sparse#21787, ##frontier#21620_use_dense#21773, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a8eb7595cda448a694af028808ea4dd6

# block kernel 59
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21773 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21773, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75359536a8834c0eb7e5b6a0ec710189

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21773 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21773, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c0c46dbffae84868b0ddf98154e29bf2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#21620_use_dense#21773 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed6adc697f64df4ae656b9447fd7400

# block kernel 62
# arguments: #frontier_stored#21791 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21792 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_size#21793 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#21794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#21795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#21797 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21789 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21790 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_est#21798 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21788 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21788, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ed33314128204840ade3ed0c14775860(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21620_alt#21708_nnz_count#21712 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#27283 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#21620_alt#21708_nnz_count#21712_local#27370 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21620_alt#21708_nnz_count#21712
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
    Finch.@finch_kernel function kernel_e32ec5c86d3c448889ac8d6c06266adb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#21620_alt#21708_stored#21799 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_stored#21800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21801 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21802 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_to_sparse#21803 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_to_sparse#21803, ##frontier#21620_use_dense#21788, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a8eb7595cda448a694af028808ea4dd6

# block kernel 65
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21788 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21788, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75359536a8834c0eb7e5b6a0ec710189

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21788 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#27373 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21788, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3218299b5b014ea7924a4bb73b114e13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#21620_use_dense#21788 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed6adc697f64df4ae656b9447fd7400

# block kernel 68
# arguments: #frontier_stored#21632 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#21634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#21635 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#21637 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_size#21638 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#21640 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#21641 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#21642 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#21643 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #push_pull_condition#21643, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_63e27bf7ce3544848e879ae38b4868c1

# block kernel 69
# arguments: #frontier_stored#21807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21660_size#21808 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#21809 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#21810 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21660_stored#21812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21805 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21806 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_est#21813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21804 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21804, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5d4e325ecc2c4d09904b1b26283d7505(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21620_alt#21708_nnz_count#21712 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#21620_alt#21708_nnz_count#21712_local#27999 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21620_alt#21708_nnz_count#21712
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
    Finch.@finch_kernel function kernel_78cc198f04af4d34a047e22169b6c3e9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#21620_alt#21708_stored#21814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_stored#21815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21816 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21817 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21804 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_to_sparse#21818 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_to_sparse#21818, ##frontier#21620_use_dense#21804, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a8eb7595cda448a694af028808ea4dd6

# block kernel 72
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21804 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21804, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75359536a8834c0eb7e5b6a0ec710189

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21804 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21804, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0705e402df944c1ba7491d5127d53430(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#21620_use_dense#21804 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed6adc697f64df4ae656b9447fd7400

# block kernel 75
# arguments: #frontier_stored#21822 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#21660_size#21823 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_size#21824 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#21660_stored#21825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#21826 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#21828 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21820 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21821 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_est#21829 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21819 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21819, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ad92ad6f5fd94afc855c1f27ef29d723(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#21620_alt#21708_nnz_count#21712 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#28442 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#21620_alt#21708_nnz_count#21712_local#28529 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#21620_alt#21708_nnz_count#21712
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
    Finch.@finch_kernel function kernel_20978025a0db42318b1a5b7563c8cdec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#21620_alt#21708_stored#21830 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_stored#21831 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#21620_alt#21708_size#21832 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#21620_alt#21708_size#21833 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21819 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_to_sparse#21834 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_to_sparse#21834, ##frontier#21620_use_dense#21819, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a8eb7595cda448a694af028808ea4dd6

# block kernel 78
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_use_dense#21819 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21819, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_75359536a8834c0eb7e5b6a0ec710189

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_use_dense#21819 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#28532 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_use_dense#21819, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a927afd5406a481ba13f6d9a12449a29(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#21620_use_dense#21819 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ed6adc697f64df4ae656b9447fd7400

# block kernel 81
# arguments: ##frontier#21620_stored#21652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_stored#21653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_size#21650 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21644_size#21651 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#21654 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c96d4d2e078e449d96e6f3ecdeba8f6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 82
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#21644_nnz_count#21648 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#21644_nnz_count#21648_local#29139 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#21644_nnz_count#21648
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
    Finch.@finch_kernel function kernel_3420ddfb65f84bec823b37b5afaa9b94(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#21644_stored#21655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_stored#21656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_size#21657 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21644_size#21658 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#21659 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_to_sparse#21659, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ccebdf4989764ca8a011669789735ae7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 84
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6f2afb2324e749e6845c55f47abc8e3e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6f2afb2324e749e6845c55f47abc8e3e

# block kernel 86
# arguments: ##frontier#21620_stored#21652 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_stored#21653 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_size#21650 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21644_size#21651 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#21654 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c96d4d2e078e449d96e6f3ecdeba8f6a

# block kernel 87
# arguments: #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#21644_nnz_count#21648 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#21644_nnz_count#21648_local#29583 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#21644_nnz_count#21648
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
    Finch.@finch_kernel function kernel_3c5c261c1b884a8c941c0151b52c0174(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#21644_stored#21655 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_stored#21656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#21644_size#21657 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#21644_size#21658 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#21659 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_to_sparse#21659, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ccebdf4989764ca8a011669789735ae7

# block kernel 89
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b3578ea39fa84a93bc8f8157b75f6ba9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_78ca69c9319e4ff9898a3c162fbb5bb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier_use_dense#21649 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21647 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_in_dense#21647, #frontier_use_dense#21649, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_27068ec406c443edb7502b29f4feb644(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 92
# arguments: #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21647 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#29936 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_in_dense#21647, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_67ceeecd12f240d2a54f978443a62482(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#21631_stored#21639 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21736 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#21631_stored#21827 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#21620_alt#21708 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#21631 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#21636 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21720 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21780 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#21811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#21620 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#21644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#21647 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#21660 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#30026 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#21631_stored#21639, ##G_T#21631_stored#21736, ##G_T#21631_stored#21766, ##G_T#21631_stored#21796, ##G_T#21631_stored#21827, ##frontier#21620_alt#21708, ##frontier#21620_in_dense#21711, #G_T#21631, #G_stored#21636, #G_stored#21720, #G_stored#21750, #G_stored#21780, #G_stored#21811, #frontier#21620, #frontier_alt#21644, #frontier_in_dense#21647, #unvisited_alt#21660, #unvisited_in_dense#21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0492f39069d54efcbe96b5cd681aa13a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: #unvisited_in_dense#21663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#21620_in_dense#21711 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#21707 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#21620_in_dense#21711, #unvisited_in_alt#21707, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_7f2f62a5306a454082a16e7cb2c49c32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#21628 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#21628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c24f6f1af59c4165a280eda8896377af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#21628 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21835, #W_in_dense#21838, #condition#21628, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a2655471af344e96b2973fa192c6cc2c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 97
# arguments: #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#21628 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21835, #W_in_dense#21838, #condition#21628, #upd_alt#21851, #upd_in_dense#21854, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f2de81c54e044555a6ebb63182e6f2eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#21615 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21616 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#21629 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#21629_local#30226 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#21615, #H_size#21616, #H_slice#21614, #W_alt#21835, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a5547f2d0ddb4dc89b560bcb0821fd61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#21614_stored#21843 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#21614_stored#21844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#21835_size#21841 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#21835_size#21842 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21615 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21616 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#21845 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#21840 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#21615, #H_size#21616, #H_slice#21614, #W_alt#21835, #W_use_dense#21840, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_b1ed4f238f61457fb40b6703245d39c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: #H_slice#21614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#21615 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21616 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#21835_nnz_count#21839 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#21835_nnz_count#21839_local#30335 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#21615, #H_size#21616, #W_alt#21835, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#21835_nnz_count#21839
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
    Finch.@finch_kernel function kernel_236447dbaa0c4918adac325311cfd793(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#21835_stored#21846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#21835_stored#21847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#21835_size#21848 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#21835_size#21849 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21615 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21616 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#21840 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#21850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#21615, #H_size#21616, #W_alt#21835, #W_to_sparse#21850, #W_use_dense#21840, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d82e94577ad949379dccb7c662bdc1d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 102
# arguments: #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#21615 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21616 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#21840 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#21615, #H_size#21616, #W_alt#21835, #W_use_dense#21840, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_6d343298d9b84c0a9dab0e7bf0394145(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#21614 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#21615 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21616 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#21840 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#21615, #H_size#21616, #W_alt#21835, #W_use_dense#21840, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_fb0698ec9bbc4fcb9f4676ed4d8d3b07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#21840 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#21615 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#21616 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#21615, #H_size#21616, #W_alt#21835, #W_in_dense#21838, #W_use_dense#21840, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1898102e1eed4c89a92e932dced6a290(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21617 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#21840 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#21630 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#21630_local#30579 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#21617, #W_alt#21835, #W_in_dense#21838, #W_use_dense#21840, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ce269aedaeb74e1eb6bcb012c8ebda45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#21617_stored#21859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#21617_stored#21860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21851_size#21857 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21851_size#21858 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21617 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#21861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#21856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#21617, #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_use_dense#21856, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d642ece9a27d4be0a8cae9dc65f0410e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 107
# arguments: #H_slice#21617 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#21851_nnz_count#21855 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#21851_nnz_count#21855_local#30687 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#21851_nnz_count#21855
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
    Finch.@finch_kernel function kernel_4d90ad63a18a4667a14d19f785b86db5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#21851_stored#21862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21851_stored#21863 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21851_size#21864 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21851_size#21865 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21856 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#21866 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_to_sparse#21866, #upd_use_dense#21856, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9a6c660204dd46338dd4698416dd44d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 109
# arguments: #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#21856 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_use_dense#21856, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e38817cefd44456b99b2afe2ecfe98fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#21617 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21856 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_use_dense#21856, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1688acd18915457bbc9cd6af692b8fc7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#21856 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_in_dense#21854, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_be53c7062ce5497b914efe55d2ee6886(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 112
# arguments: ##H_slice#21617_stored#21870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#21617_stored#21871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21851_size#21868 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21851_size#21869 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#21617 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#21872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#21867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#21617, #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_use_dense#21867, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_d642ece9a27d4be0a8cae9dc65f0410e

# block kernel 113
# arguments: #H_slice#21617 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#21851_nnz_count#21855 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#21851_nnz_count#21855_local#30980 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#21851_nnz_count#21855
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
    Finch.@finch_kernel function kernel_8b02fea59ba243d4b72c7e7bb9b3d0f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#21851_stored#21873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21851_stored#21874 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#21851_size#21875 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#21851_size#21876 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21867 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#21877 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_to_sparse#21877, #upd_use_dense#21867, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_9a6c660204dd46338dd4698416dd44d0

# block kernel 115
# arguments: #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#21867 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_use_dense#21867, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_e38817cefd44456b99b2afe2ecfe98fe

# block kernel 116
# arguments: #H_slice#21617 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#21867 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_use_dense#21867, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9b2ec61f821f4e89b208bfd281638fe5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#21867 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_in_dense#21854, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_be53c7062ce5497b914efe55d2ee6886

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#21854 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_in_dense#21854, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_970e7f92deff4b8cabec2dd74a0a38e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21854 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#21835, #W_in_dense#21838, #upd_alt#21851, #upd_in_dense#21854, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_03791ca024f643ef8c8d122594cb2ebf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#21835 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#21838 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#21851 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#21854 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#21625 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#21628 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#21835, #W_in_dense#21838, #condition#21628, #upd_alt#21851, #upd_in_dense#21854, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_bb7e591815a84aab87e553a6d0b2c413(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#21623 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#31314 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_a19b5771afaf4fcc9cf7dfd62fba9f6c(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_21664, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_21664_local_21927, _init_arg_21621, _init_arg_21622, _frontier_21620, _G_T_21631, _G_stored_21636, __G_T_21631_stored_21639, _init_arg_21645, _init_arg_21646, _frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, _frontier_in_dense_21647, _init_arg_21661, _init_arg_21662, _unvisited_alt_21660, _unvisited_in_dense_21663, _init_arg_21709, _init_arg_21710, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, __frontier_21620_in_dense_21711, _G_stored_21720, __G_T_21631_stored_21736, _G_stored_21750, __G_T_21631_stored_21766, _G_stored_21780, __G_T_21631_stored_21796, _G_stored_21811, __G_T_21631_stored_21827, _init_arg_21627, __init_arg_21627_local_22285, _unvisited_size_21666, _unvisited_size_21667, _unvisited_stored_21668, _unvisited_stored_21669, _unvisited_est_21670, _unvisited_use_dense_21665, _unvisited_nnz_delta_22546, __unvisited_nnz_delta_22546_local_22632, _unvisited_stored_21671, _unvisited_stored_21672, _unvisited_size_21673, _unvisited_size_21674, _unvisited_to_sparse_21675, _unvisited_size_21676, _unvisited_size_21677, __unvisited_alt_21660_stored_21678, __unvisited_alt_21660_stored_21679, _unvisited_est_21680, __unvisited_nnz_count_21664_local_23056, _unvisited_stored_21681, _unvisited_stored_21682, _unvisited_size_21683, _unvisited_size_21684, _unvisited_to_sparse_21685, _frontier_stored_21632, _unvisited_stored_21633, _frontier_stored_21634, _G_size_21635, _unvisited_stored_21637, __G_T_21631_size_21638, _frontier_size_21640, _push_pull_cost_21641, _push_pull_cost_21642, _push_pull_condition_21643, ___frontier_21620_alt_21708_size_21714, ___frontier_21620_alt_21708_size_21715, __frontier_alt_21644_size_21716, _unvisited_stored_21717, __frontier_alt_21644_size_21718, _G_size_21719, _unvisited_stored_21721, __frontier_21620_est_21722, __frontier_21620_use_dense_21713, ____frontier_21620_alt_21708_nnz_count_21712_local_23592, ___frontier_21620_alt_21708_stored_21723, ___frontier_21620_alt_21708_stored_21724, ___frontier_21620_alt_21708_size_21725, ___frontier_21620_alt_21708_size_21726, __frontier_21620_to_sparse_21727, ___frontier_21620_alt_21708_size_21729, ___frontier_21620_alt_21708_size_21730, __frontier_alt_21644_size_21731, _unvisited_stored_21732, __G_T_21631_size_21733, _unvisited_stored_21734, __frontier_alt_21644_size_21735, __frontier_21620_est_21737, __frontier_21620_use_dense_21728, _short_circuit_24033, ____frontier_21620_alt_21708_nnz_count_21712_local_24120, ___frontier_21620_alt_21708_stored_21738, ___frontier_21620_alt_21708_stored_21739, ___frontier_21620_alt_21708_size_21740, ___frontier_21620_alt_21708_size_21741, __frontier_21620_to_sparse_21742, _short_circuit_24123, ___frontier_21620_alt_21708_size_21744, ___frontier_21620_alt_21708_size_21745, __frontier_alt_21644_size_21746, __unvisited_alt_21660_size_21747, __frontier_alt_21644_size_21748, _G_size_21749, __unvisited_alt_21660_stored_21751, __frontier_21620_est_21752, __frontier_21620_use_dense_21743, ____frontier_21620_alt_21708_nnz_count_21712_local_24749, ___frontier_21620_alt_21708_stored_21753, ___frontier_21620_alt_21708_stored_21754, ___frontier_21620_alt_21708_size_21755, ___frontier_21620_alt_21708_size_21756, __frontier_21620_to_sparse_21757, ___frontier_21620_alt_21708_size_21759, ___frontier_21620_alt_21708_size_21760, __frontier_alt_21644_size_21761, __unvisited_alt_21660_size_21762, __G_T_21631_size_21763, __unvisited_alt_21660_stored_21764, __frontier_alt_21644_size_21765, __frontier_21620_est_21767, __frontier_21620_use_dense_21758, _short_circuit_25190, ____frontier_21620_alt_21708_nnz_count_21712_local_25277, ___frontier_21620_alt_21708_stored_21768, ___frontier_21620_alt_21708_stored_21769, ___frontier_21620_alt_21708_size_21770, ___frontier_21620_alt_21708_size_21771, __frontier_21620_to_sparse_21772, _short_circuit_25280, __init_arg_21627_local_22373, _unvisited_size_21687, _unvisited_size_21688, _unvisited_stored_21689, _unvisited_stored_21690, _unvisited_est_21691, _unvisited_use_dense_21686, _unvisited_nnz_delta_25794, __unvisited_nnz_delta_25794_local_25880, _unvisited_stored_21692, _unvisited_stored_21693, _unvisited_size_21694, _unvisited_size_21695, _unvisited_to_sparse_21696, _unvisited_size_21697, _unvisited_size_21698, __unvisited_alt_21660_stored_21699, __unvisited_alt_21660_stored_21700, _unvisited_est_21701, __unvisited_nnz_count_21664_local_26304, _unvisited_stored_21702, _unvisited_stored_21703, _unvisited_size_21704, _unvisited_size_21705, _unvisited_to_sparse_21706, ___frontier_21620_alt_21708_size_21774, ___frontier_21620_alt_21708_size_21775, _frontier_stored_21776, _unvisited_stored_21777, _frontier_stored_21778, _G_size_21779, _unvisited_stored_21781, __frontier_21620_est_21782, __frontier_21620_use_dense_21773, ____frontier_21620_alt_21708_nnz_count_21712_local_26840, ___frontier_21620_alt_21708_stored_21783, ___frontier_21620_alt_21708_stored_21784, ___frontier_21620_alt_21708_size_21785, ___frontier_21620_alt_21708_size_21786, __frontier_21620_to_sparse_21787, ___frontier_21620_alt_21708_size_21789, ___frontier_21620_alt_21708_size_21790, _frontier_stored_21791, _unvisited_stored_21792, __G_T_21631_size_21793, _unvisited_stored_21794, _frontier_stored_21795, _frontier_size_21797, __frontier_21620_est_21798, __frontier_21620_use_dense_21788, _short_circuit_27283, ____frontier_21620_alt_21708_nnz_count_21712_local_27370, ___frontier_21620_alt_21708_stored_21799, ___frontier_21620_alt_21708_stored_21800, ___frontier_21620_alt_21708_size_21801, ___frontier_21620_alt_21708_size_21802, __frontier_21620_to_sparse_21803, _short_circuit_27373, ___frontier_21620_alt_21708_size_21805, ___frontier_21620_alt_21708_size_21806, _frontier_stored_21807, __unvisited_alt_21660_size_21808, _frontier_stored_21809, _G_size_21810, __unvisited_alt_21660_stored_21812, __frontier_21620_est_21813, __frontier_21620_use_dense_21804, ____frontier_21620_alt_21708_nnz_count_21712_local_27999, ___frontier_21620_alt_21708_stored_21814, ___frontier_21620_alt_21708_stored_21815, ___frontier_21620_alt_21708_size_21816, ___frontier_21620_alt_21708_size_21817, __frontier_21620_to_sparse_21818, ___frontier_21620_alt_21708_size_21820, ___frontier_21620_alt_21708_size_21821, _frontier_stored_21822, __unvisited_alt_21660_size_21823, __G_T_21631_size_21824, __unvisited_alt_21660_stored_21825, _frontier_stored_21826, _frontier_size_21828, __frontier_21620_est_21829, __frontier_21620_use_dense_21819, _short_circuit_28442, ____frontier_21620_alt_21708_nnz_count_21712_local_28529, ___frontier_21620_alt_21708_stored_21830, ___frontier_21620_alt_21708_stored_21831, ___frontier_21620_alt_21708_size_21832, ___frontier_21620_alt_21708_size_21833, __frontier_21620_to_sparse_21834, _short_circuit_28532, __frontier_alt_21644_size_21650, __frontier_alt_21644_size_21651, __frontier_21620_stored_21652, __frontier_21620_stored_21653, _frontier_est_21654, _frontier_use_dense_21649, ___frontier_alt_21644_nnz_count_21648_local_29139, __frontier_alt_21644_stored_21655, __frontier_alt_21644_stored_21656, __frontier_alt_21644_size_21657, __frontier_alt_21644_size_21658, _frontier_to_sparse_21659, ___frontier_alt_21644_nnz_count_21648_local_29583, _nonempty_local_29936, _nonempty_local_30026, _unvisited_in_alt_21707, _condition_21628, _init_arg_21836, _init_arg_21837, _W_alt_21835, __W_alt_21835_nnz_count_21839, _W_in_dense_21838, _init_arg_21852, _init_arg_21853, _upd_alt_21851, __upd_alt_21851_nnz_count_21855, _upd_in_dense_21854, _H_size_21615, _H_size_21616, _H_slice_21614, _init_arg_21629, __init_arg_21629_local_30226, __W_alt_21835_size_21841, __W_alt_21835_size_21842, __H_slice_21614_stored_21843, __H_slice_21614_stored_21844, _W_est_21845, _W_use_dense_21840, ___W_alt_21835_nnz_count_21839_local_30335, __W_alt_21835_stored_21846, __W_alt_21835_stored_21847, __W_alt_21835_size_21848, __W_alt_21835_size_21849, _W_to_sparse_21850, _H_slice_21617, _init_arg_21630, __init_arg_21630_local_30579, __upd_alt_21851_size_21857, __upd_alt_21851_size_21858, __H_slice_21617_stored_21859, __H_slice_21617_stored_21860, _upd_est_21861, _upd_use_dense_21856, ___upd_alt_21851_nnz_count_21855_local_30687, __upd_alt_21851_stored_21862, __upd_alt_21851_stored_21863, __upd_alt_21851_size_21864, __upd_alt_21851_size_21865, _upd_to_sparse_21866, __upd_alt_21851_size_21868, __upd_alt_21851_size_21869, __H_slice_21617_stored_21870, __H_slice_21617_stored_21871, _upd_est_21872, _upd_use_dense_21867, ___upd_alt_21851_nnz_count_21855_local_30980, __upd_alt_21851_stored_21873, __upd_alt_21851_stored_21874, __upd_alt_21851_size_21875, __upd_alt_21851_size_21876, _upd_to_sparse_21877, _d_21625, centrality, _centrality_21623, _nS0_local_31314
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_21664 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_21664 = glam_release!(_unvisited_nnz_count_21664, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_21664 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_21664_local_21927 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_21664, ) = kernel_684cab188f944274bf977598a70f7ea9(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_21664, __unvisited_nnz_count_21664_local_21927, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_21664_local_21927 = glam_release!(__unvisited_nnz_count_21664_local_21927, glam_args)
    _init_arg_21621 = glam_size(frontier, 0)
    _init_arg_21622 = glam_size(frontier, 1)
    _frontier_21620 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21621[]) * Int(_init_arg_21622[]))), Int(_init_arg_21622[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_21621[]) + 1)), zeros(Bool, Int(_init_arg_21621[]) * Int(_init_arg_21622[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_21621[])))
    _init_arg_21621 = glam_release!(_init_arg_21621, glam_args)
    _init_arg_21622 = glam_release!(_init_arg_21622, glam_args)
    _G_T_21631 = glam_transpose(G, (1, 0,))
    _G_stored_21636 = glam_dimension_size(G, 1)
    __G_T_21631_stored_21639 = glam_dimension_size(_G_T_21631, 1)
    _init_arg_21645 = glam_size(frontier, 0)
    _init_arg_21646 = glam_size(frontier, 1)
    _frontier_alt_21644 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21645[]) * Int(_init_arg_21646[]))), Int(_init_arg_21646[])), Int(_init_arg_21645[])))
    _init_arg_21645 = glam_release!(_init_arg_21645, glam_args)
    _init_arg_21646 = glam_release!(_init_arg_21646, glam_args)
    __frontier_alt_21644_nnz_count_21648 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_21647 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_21631_stored_21639, _G_T_21631, _G_stored_21636, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_0dda3d856d364bb0a0460cf047663d3b(__G_T_21631_stored_21639, _G_T_21631, _G_stored_21636, _frontier_21620, _frontier_alt_21644, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_21647)
    _init_arg_21661 = glam_size(unvisited, 0)
    _init_arg_21662 = glam_size(unvisited, 1)
    _unvisited_alt_21660 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_21661[]) * Int(_init_arg_21662[]))), Int(_init_arg_21662[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_21661[]) + 1)), zeros(Bool, Int(_init_arg_21661[]) * Int(_init_arg_21662[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_21661[])))
    _init_arg_21661 = glam_release!(_init_arg_21661, glam_args)
    _init_arg_21662 = glam_release!(_init_arg_21662, glam_args)
    _unvisited_in_dense_21663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_21631_stored_21639, _G_T_21631, _G_stored_21636, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_de1e1829446c41bd833b6cc19019d28e(__G_T_21631_stored_21639, _G_T_21631, _G_stored_21636, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_21663)
    _init_arg_21709 = glam_size(_frontier_21620, 0)
    _init_arg_21710 = glam_size(_frontier_21620, 1)
    __frontier_21620_alt_21708 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21709[]) * Int(_init_arg_21710[]))), Int(_init_arg_21710[])), Int(_init_arg_21709[])))
    _init_arg_21709 = glam_release!(_init_arg_21709, glam_args)
    _init_arg_21710 = glam_release!(_init_arg_21710, glam_args)
    ___frontier_21620_alt_21708_nnz_count_21712 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_21631_stored_21639, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_a108911d40ac47ad940ae4c107224e32(__G_T_21631_stored_21639, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_21620_in_dense_21711)
    _G_stored_21720 = glam_dimension_size(G, 1)
    __G_T_21631_stored_21736 = glam_dimension_size(_G_T_21631, 1)
    _G_stored_21750 = glam_dimension_size(G, 1)
    __G_T_21631_stored_21766 = glam_dimension_size(_G_T_21631, 1)
    _G_stored_21780 = glam_dimension_size(G, 1)
    __G_T_21631_stored_21796 = glam_dimension_size(_G_T_21631, 1)
    _G_stored_21811 = glam_dimension_size(G, 1)
    __G_T_21631_stored_21827 = glam_dimension_size(_G_T_21631, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_61a0b91f5bbb45879cd5fb9d052210ab(d, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_21620_in_dense_21711 = glam_release!(__frontier_21620_in_dense_21711, glam_args)
        if _frontier_in_dense_21647[]
            _frontier_in_dense_21647 = glam_release!(_frontier_in_dense_21647, glam_args)
            _init_arg_21627 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_21627_local_22285 = Finch.Scalar{0, Int64}(0)
            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f789d2edf9bc4ad1b50d6acba2bc2877(paths, _frontier_alt_21644, d, H, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_alt_21660, _unvisited_in_dense_21663, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_21627, __init_arg_21627_local_22285, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_21627_local_22285 = glam_release!(__init_arg_21627_local_22285, glam_args)
            _init_arg_21627 = glam_release!(_init_arg_21627, glam_args)
            if _unvisited_in_dense_21663[]
                _unvisited_in_dense_21663 = glam_release!(_unvisited_in_dense_21663, glam_args)
                _unvisited_size_21666 = glam_size(unvisited, 0)
                _unvisited_size_21667 = glam_size(unvisited, 1)
                _unvisited_stored_21668 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                _unvisited_stored_21669 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                _unvisited_est_21670 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_21665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7de9c2dae76146b9981b441244092535(_unvisited_stored_21668, _unvisited_stored_21669, _unvisited_size_21666, _unvisited_size_21667, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_21670, _unvisited_use_dense_21665)
                _unvisited_est_21670 = glam_release!(_unvisited_est_21670, glam_args)
                _unvisited_size_21666 = glam_release!(_unvisited_size_21666, glam_args)
                _unvisited_size_21667 = glam_release!(_unvisited_size_21667, glam_args)
                _unvisited_stored_21668 = glam_release!(_unvisited_stored_21668, glam_args)
                _unvisited_stored_21669 = glam_release!(_unvisited_stored_21669, glam_args)
                if _unvisited_use_dense_21665[]
                    _unvisited_nnz_delta_22546 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_22546_local_22632 = Finch.Scalar{0, Int64}(0)
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_21664, ) = kernel_877e3dba7f5f45d8b967786c5fdb53ab(unvisited, _frontier_alt_21644, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_21664, _unvisited_nnz_delta_22546, __unvisited_nnz_delta_22546_local_22632, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_22546_local_22632 = glam_release!(__unvisited_nnz_delta_22546_local_22632, glam_args)
                    _unvisited_nnz_delta_22546 = glam_release!(_unvisited_nnz_delta_22546, glam_args)
                    _unvisited_use_dense_21665 = glam_release!(_unvisited_use_dense_21665, glam_args)
                    _unvisited_stored_21671 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                    _unvisited_stored_21672 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                    _unvisited_size_21673 = glam_size(unvisited, 0)
                    _unvisited_size_21674 = glam_size(unvisited, 1)
                    _unvisited_use_dense_21665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_21675 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_to_sparse_21675, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c3a0611168224a2ea1a78690b9fa244b(_unvisited_stored_21671, _unvisited_stored_21672, _unvisited_size_21673, _unvisited_size_21674, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_21665, _unvisited_to_sparse_21675)
                    _unvisited_size_21673 = glam_release!(_unvisited_size_21673, glam_args)
                    _unvisited_size_21674 = glam_release!(_unvisited_size_21674, glam_args)
                    _unvisited_stored_21671 = glam_release!(_unvisited_stored_21671, glam_args)
                    _unvisited_stored_21672 = glam_release!(_unvisited_stored_21672, glam_args)
                    if _unvisited_to_sparse_21675[]
                        _unvisited_to_sparse_21675 = glam_release!(_unvisited_to_sparse_21675, glam_args)
                        _unvisited_alt_21660 = glam_release!(_unvisited_alt_21660, glam_args)
                        _unvisited_alt_21660 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f0c5b9e9865a4e3185bd028532cd8da6(unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21660, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_21675 = glam_release!(_unvisited_to_sparse_21675, glam_args)
                    end
                else
                    _unvisited_alt_21660 = glam_release!(_unvisited_alt_21660, glam_args)
                    _unvisited_alt_21660 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1ecfe81c005a441980dba145ab9609d1(unvisited, _frontier_alt_21644, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21660, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_21663 = glam_release!(_unvisited_in_dense_21663, glam_args)
                _unvisited_size_21676 = glam_size(unvisited, 0)
                _unvisited_size_21677 = glam_size(unvisited, 1)
                __unvisited_alt_21660_stored_21678 = glam_dimension_size(_unvisited_alt_21660, 0)
                __unvisited_alt_21660_stored_21679 = glam_dimension_size(_unvisited_alt_21660, 1)
                _unvisited_est_21680 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_21665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7de9c2dae76146b9981b441244092535(__unvisited_alt_21660_stored_21678, __unvisited_alt_21660_stored_21679, _unvisited_size_21676, _unvisited_size_21677, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_21680, _unvisited_use_dense_21665)
                __unvisited_alt_21660_stored_21678 = glam_release!(__unvisited_alt_21660_stored_21678, glam_args)
                __unvisited_alt_21660_stored_21679 = glam_release!(__unvisited_alt_21660_stored_21679, glam_args)
                _unvisited_est_21680 = glam_release!(_unvisited_est_21680, glam_args)
                _unvisited_size_21676 = glam_release!(_unvisited_size_21676, glam_args)
                _unvisited_size_21677 = glam_release!(_unvisited_size_21677, glam_args)
                if _unvisited_use_dense_21665[]
                    _unvisited_nnz_count_21664 = glam_release!(_unvisited_nnz_count_21664, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_21660, 0), finch_size(_unvisited_alt_21660, 1), ))
                    _unvisited_nnz_count_21664 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_21664_local_23056 = Finch.Scalar{0, Int64}(0)
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_21664, ) = kernel_d8b909f06dc2455094b65f0f0e072b28(_unvisited_alt_21660, _frontier_alt_21644, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_21664, __unvisited_nnz_count_21664_local_23056, finch_size(_unvisited_alt_21660, 0), finch_size(_unvisited_alt_21660, 1))
                    __unvisited_nnz_count_21664_local_23056 = glam_release!(__unvisited_nnz_count_21664_local_23056, glam_args)
                    _unvisited_use_dense_21665 = glam_release!(_unvisited_use_dense_21665, glam_args)
                    _unvisited_stored_21681 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                    _unvisited_stored_21682 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                    _unvisited_size_21683 = glam_size(unvisited, 0)
                    _unvisited_size_21684 = glam_size(unvisited, 1)
                    _unvisited_use_dense_21665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_21685 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_to_sparse_21685, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c3a0611168224a2ea1a78690b9fa244b(_unvisited_stored_21681, _unvisited_stored_21682, _unvisited_size_21683, _unvisited_size_21684, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_21665, _unvisited_to_sparse_21685)
                    _unvisited_size_21683 = glam_release!(_unvisited_size_21683, glam_args)
                    _unvisited_size_21684 = glam_release!(_unvisited_size_21684, glam_args)
                    _unvisited_stored_21681 = glam_release!(_unvisited_stored_21681, glam_args)
                    _unvisited_stored_21682 = glam_release!(_unvisited_stored_21682, glam_args)
                    if _unvisited_to_sparse_21685[]
                        _unvisited_to_sparse_21685 = glam_release!(_unvisited_to_sparse_21685, glam_args)
                        _unvisited_alt_21660 = glam_release!(_unvisited_alt_21660, glam_args)
                        _unvisited_alt_21660 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f0c5b9e9865a4e3185bd028532cd8da6(unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21660, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_21685 = glam_release!(_unvisited_to_sparse_21685, glam_args)
                    end
                else
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_030a0ba5e85847d1a0ed65b98a023c6a(_unvisited_alt_21660, _frontier_alt_21644, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_21660, 0), finch_size(_unvisited_alt_21660, 1))
                end
            end
            _unvisited_in_dense_21663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, _unvisited_use_dense_21665, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c19a18cf5f814b9e9a7d5638b2d67185(_unvisited_use_dense_21665, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_21663)
            _frontier_stored_21632 = glam_nnz(_frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, 0)
            if _unvisited_use_dense_21665[]
                _unvisited_use_dense_21665 = glam_release!(_unvisited_use_dense_21665, glam_args)
                _unvisited_stored_21633 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                _frontier_stored_21634 = glam_nnz(_frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, 1)
                _G_size_21635 = glam_size(G, 0)
                _unvisited_stored_21637 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                __G_T_21631_size_21638 = glam_size(_G_T_21631, 0)
                _frontier_size_21640 = glam_size(_frontier_alt_21644, 1)
                _push_pull_cost_21641 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_21642 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_21643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _push_pull_condition_21643, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_63e27bf7ce3544848e879ae38b4868c1(_frontier_stored_21632, _unvisited_stored_21633, _frontier_stored_21634, _G_size_21635, _G_stored_21636, _unvisited_stored_21637, __G_T_21631_size_21638, __G_T_21631_stored_21639, _frontier_size_21640, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_21641, _push_pull_cost_21642, _push_pull_condition_21643)
                __G_T_21631_size_21638 = glam_release!(__G_T_21631_size_21638, glam_args)
                _G_size_21635 = glam_release!(_G_size_21635, glam_args)
                _frontier_size_21640 = glam_release!(_frontier_size_21640, glam_args)
                _frontier_stored_21632 = glam_release!(_frontier_stored_21632, glam_args)
                _frontier_stored_21634 = glam_release!(_frontier_stored_21634, glam_args)
                _push_pull_cost_21641 = glam_release!(_push_pull_cost_21641, glam_args)
                _push_pull_cost_21642 = glam_release!(_push_pull_cost_21642, glam_args)
                _unvisited_stored_21633 = glam_release!(_unvisited_stored_21633, glam_args)
                _unvisited_stored_21637 = glam_release!(_unvisited_stored_21637, glam_args)
                if _push_pull_condition_21643[]
                    _push_pull_condition_21643 = glam_release!(_push_pull_condition_21643, glam_args)
                    ___frontier_21620_alt_21708_size_21714 = glam_size(__frontier_21620_alt_21708, 0)
                    ___frontier_21620_alt_21708_size_21715 = glam_size(__frontier_21620_alt_21708, 1)
                    __frontier_alt_21644_size_21716 = glam_size(_frontier_alt_21644, 0)
                    _unvisited_stored_21717 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                    __frontier_alt_21644_size_21718 = glam_size(_frontier_alt_21644, 1)
                    _G_size_21719 = glam_size(G, 0)
                    _unvisited_stored_21721 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                    __frontier_21620_est_21722 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_21620_use_dense_21713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21713, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f93e8e83dd524f3fad2aa6bf6c6394ee(__frontier_alt_21644_size_21716, _unvisited_stored_21717, __frontier_alt_21644_size_21718, _G_size_21719, _G_stored_21720, _unvisited_stored_21721, ___frontier_21620_alt_21708_size_21714, ___frontier_21620_alt_21708_size_21715, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_est_21722, __frontier_21620_use_dense_21713)
                    ___frontier_21620_alt_21708_size_21714 = glam_release!(___frontier_21620_alt_21708_size_21714, glam_args)
                    ___frontier_21620_alt_21708_size_21715 = glam_release!(___frontier_21620_alt_21708_size_21715, glam_args)
                    __frontier_21620_est_21722 = glam_release!(__frontier_21620_est_21722, glam_args)
                    __frontier_alt_21644_size_21716 = glam_release!(__frontier_alt_21644_size_21716, glam_args)
                    __frontier_alt_21644_size_21718 = glam_release!(__frontier_alt_21644_size_21718, glam_args)
                    _G_size_21719 = glam_release!(_G_size_21719, glam_args)
                    _unvisited_stored_21717 = glam_release!(_unvisited_stored_21717, glam_args)
                    _unvisited_stored_21721 = glam_release!(_unvisited_stored_21721, glam_args)
                    if __frontier_21620_use_dense_21713[]
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
                        __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
                        __frontier_21620_alt_21708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_21644, 0), finch_size(G, 1), ))
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_21620_alt_21708_nnz_count_21712_local_23592 = Finch.Scalar{0, Int64}(0)
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21620_alt_21708_nnz_count_21712, ) = kernel_54b00ebd2a62434d898309ab33fdbe35(_frontier_alt_21644, G, unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_alt_21660, _unvisited_in_dense_21663, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, ____frontier_21620_alt_21708_nnz_count_21712_local_23592, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), finch_size(G, 1))
                        ____frontier_21620_alt_21708_nnz_count_21712_local_23592 = glam_release!(____frontier_21620_alt_21708_nnz_count_21712_local_23592, glam_args)
                        __frontier_21620_use_dense_21713 = glam_release!(__frontier_21620_use_dense_21713, glam_args)
                        ___frontier_21620_alt_21708_stored_21723 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
                        ___frontier_21620_alt_21708_stored_21724 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
                        ___frontier_21620_alt_21708_size_21725 = glam_size(__frontier_21620_alt_21708, 0)
                        ___frontier_21620_alt_21708_size_21726 = glam_size(__frontier_21620_alt_21708, 1)
                        __frontier_21620_use_dense_21713 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_21620_to_sparse_21727 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_to_sparse_21727, __frontier_21620_use_dense_21713, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8eb7595cda448a694af028808ea4dd6(___frontier_21620_alt_21708_stored_21723, ___frontier_21620_alt_21708_stored_21724, ___frontier_21620_alt_21708_size_21725, ___frontier_21620_alt_21708_size_21726, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_use_dense_21713, __frontier_21620_to_sparse_21727)
                        ___frontier_21620_alt_21708_size_21725 = glam_release!(___frontier_21620_alt_21708_size_21725, glam_args)
                        ___frontier_21620_alt_21708_size_21726 = glam_release!(___frontier_21620_alt_21708_size_21726, glam_args)
                        ___frontier_21620_alt_21708_stored_21723 = glam_release!(___frontier_21620_alt_21708_stored_21723, glam_args)
                        ___frontier_21620_alt_21708_stored_21724 = glam_release!(___frontier_21620_alt_21708_stored_21724, glam_args)
                        if __frontier_21620_to_sparse_21727[]
                            __frontier_21620_to_sparse_21727 = glam_release!(__frontier_21620_to_sparse_21727, glam_args)
                            _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                            _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21713, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75359536a8834c0eb7e5b6a0ec710189(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_use_dense_21713, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                        else
                            __frontier_21620_to_sparse_21727 = glam_release!(__frontier_21620_to_sparse_21727, glam_args)
                        end
                    else
                        _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                        _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_21644, 0), finch_size(G, 1), ))
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21713, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2e13a5999e534e7ca31d833bf1c8b162(_frontier_alt_21644, G, unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21713, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _unvisited_alt_21660, _unvisited_in_dense_21663, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_21620, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), finch_size(G, 1))
                    end
                    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed6adc697f64df4ae656b9447fd7400(__frontier_21620_use_dense_21713, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_in_dense_21711)
                    __frontier_21620_use_dense_21713 = glam_release!(__frontier_21620_use_dense_21713, glam_args)
                else
                    _push_pull_condition_21643 = glam_release!(_push_pull_condition_21643, glam_args)
                    ___frontier_21620_alt_21708_size_21729 = glam_size(__frontier_21620_alt_21708, 0)
                    ___frontier_21620_alt_21708_size_21730 = glam_size(__frontier_21620_alt_21708, 1)
                    __frontier_alt_21644_size_21731 = glam_size(_frontier_alt_21644, 0)
                    _unvisited_stored_21732 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                    __G_T_21631_size_21733 = glam_size(_G_T_21631, 0)
                    _unvisited_stored_21734 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                    __frontier_alt_21644_size_21735 = glam_size(_frontier_alt_21644, 1)
                    __frontier_21620_est_21737 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_21620_use_dense_21728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21728, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ed3cde1dd7b04f398b9496319b8716be(__frontier_alt_21644_size_21731, _unvisited_stored_21732, __G_T_21631_size_21733, _unvisited_stored_21734, __frontier_alt_21644_size_21735, __G_T_21631_stored_21736, ___frontier_21620_alt_21708_size_21729, ___frontier_21620_alt_21708_size_21730, __G_T_21631_stored_21639, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_est_21737, __frontier_21620_use_dense_21728)
                    ___frontier_21620_alt_21708_size_21729 = glam_release!(___frontier_21620_alt_21708_size_21729, glam_args)
                    ___frontier_21620_alt_21708_size_21730 = glam_release!(___frontier_21620_alt_21708_size_21730, glam_args)
                    __G_T_21631_size_21733 = glam_release!(__G_T_21631_size_21733, glam_args)
                    __frontier_21620_est_21737 = glam_release!(__frontier_21620_est_21737, glam_args)
                    __frontier_alt_21644_size_21731 = glam_release!(__frontier_alt_21644_size_21731, glam_args)
                    __frontier_alt_21644_size_21735 = glam_release!(__frontier_alt_21644_size_21735, glam_args)
                    _unvisited_stored_21732 = glam_release!(_unvisited_stored_21732, glam_args)
                    _unvisited_stored_21734 = glam_release!(_unvisited_stored_21734, glam_args)
                    if __frontier_21620_use_dense_21728[]
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
                        __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
                        __frontier_21620_alt_21708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_21644, 0), finch_size(_G_T_21631, 0), ))
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_24033 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_21620_alt_21708_nnz_count_21712_local_24120 = Finch.Scalar{0, Int64}(0)
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21620_alt_21708_nnz_count_21712, ) = kernel_c94fff487052481c9d3edb1865bb5b37(_frontier_alt_21644, _G_T_21631, unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, _short_circuit_24033, ____frontier_21620_alt_21708_nnz_count_21712_local_24120, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), finch_size(_G_T_21631, 0))
                        ____frontier_21620_alt_21708_nnz_count_21712_local_24120 = glam_release!(____frontier_21620_alt_21708_nnz_count_21712_local_24120, glam_args)
                        __frontier_21620_use_dense_21728 = glam_release!(__frontier_21620_use_dense_21728, glam_args)
                        _short_circuit_24033 = glam_release!(_short_circuit_24033, glam_args)
                        ___frontier_21620_alt_21708_stored_21738 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
                        ___frontier_21620_alt_21708_stored_21739 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
                        ___frontier_21620_alt_21708_size_21740 = glam_size(__frontier_21620_alt_21708, 0)
                        ___frontier_21620_alt_21708_size_21741 = glam_size(__frontier_21620_alt_21708, 1)
                        __frontier_21620_use_dense_21728 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_21620_to_sparse_21742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_to_sparse_21742, __frontier_21620_use_dense_21728, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8eb7595cda448a694af028808ea4dd6(___frontier_21620_alt_21708_stored_21738, ___frontier_21620_alt_21708_stored_21739, ___frontier_21620_alt_21708_size_21740, ___frontier_21620_alt_21708_size_21741, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_use_dense_21728, __frontier_21620_to_sparse_21742)
                        ___frontier_21620_alt_21708_size_21740 = glam_release!(___frontier_21620_alt_21708_size_21740, glam_args)
                        ___frontier_21620_alt_21708_size_21741 = glam_release!(___frontier_21620_alt_21708_size_21741, glam_args)
                        ___frontier_21620_alt_21708_stored_21738 = glam_release!(___frontier_21620_alt_21708_stored_21738, glam_args)
                        ___frontier_21620_alt_21708_stored_21739 = glam_release!(___frontier_21620_alt_21708_stored_21739, glam_args)
                        if __frontier_21620_to_sparse_21742[]
                            __frontier_21620_to_sparse_21742 = glam_release!(__frontier_21620_to_sparse_21742, glam_args)
                            _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                            _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21728, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75359536a8834c0eb7e5b6a0ec710189(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_use_dense_21728, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                        else
                            __frontier_21620_to_sparse_21742 = glam_release!(__frontier_21620_to_sparse_21742, glam_args)
                        end
                    else
                        _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                        _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_21644, 0), finch_size(_G_T_21631, 0), ))
                        _short_circuit_24123 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21728, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2c73edafd01e453d8204c30c72b682b0(_frontier_alt_21644, _G_T_21631, unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21728, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_21620, _short_circuit_24123, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), finch_size(_G_T_21631, 0))
                        _short_circuit_24123 = glam_release!(_short_circuit_24123, glam_args)
                    end
                    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed6adc697f64df4ae656b9447fd7400(__frontier_21620_use_dense_21728, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_in_dense_21711)
                    __frontier_21620_use_dense_21728 = glam_release!(__frontier_21620_use_dense_21728, glam_args)
                end
            else
                _unvisited_use_dense_21665 = glam_release!(_unvisited_use_dense_21665, glam_args)
                _unvisited_stored_21633 = glam_dimension_size(_unvisited_alt_21660, 0)
                _frontier_stored_21634 = glam_nnz(_frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, 1)
                _G_size_21635 = glam_size(G, 0)
                _unvisited_stored_21637 = glam_dimension_size(_unvisited_alt_21660, 1)
                __G_T_21631_size_21638 = glam_size(_G_T_21631, 0)
                _frontier_size_21640 = glam_size(_frontier_alt_21644, 1)
                _push_pull_cost_21641 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_21642 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_21643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _push_pull_condition_21643, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_63e27bf7ce3544848e879ae38b4868c1(_frontier_stored_21632, _unvisited_stored_21633, _frontier_stored_21634, _G_size_21635, _G_stored_21636, _unvisited_stored_21637, __G_T_21631_size_21638, __G_T_21631_stored_21639, _frontier_size_21640, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_21641, _push_pull_cost_21642, _push_pull_condition_21643)
                __G_T_21631_size_21638 = glam_release!(__G_T_21631_size_21638, glam_args)
                _G_size_21635 = glam_release!(_G_size_21635, glam_args)
                _frontier_size_21640 = glam_release!(_frontier_size_21640, glam_args)
                _frontier_stored_21632 = glam_release!(_frontier_stored_21632, glam_args)
                _frontier_stored_21634 = glam_release!(_frontier_stored_21634, glam_args)
                _push_pull_cost_21641 = glam_release!(_push_pull_cost_21641, glam_args)
                _push_pull_cost_21642 = glam_release!(_push_pull_cost_21642, glam_args)
                _unvisited_stored_21633 = glam_release!(_unvisited_stored_21633, glam_args)
                _unvisited_stored_21637 = glam_release!(_unvisited_stored_21637, glam_args)
                if _push_pull_condition_21643[]
                    _push_pull_condition_21643 = glam_release!(_push_pull_condition_21643, glam_args)
                    ___frontier_21620_alt_21708_size_21744 = glam_size(__frontier_21620_alt_21708, 0)
                    ___frontier_21620_alt_21708_size_21745 = glam_size(__frontier_21620_alt_21708, 1)
                    __frontier_alt_21644_size_21746 = glam_size(_frontier_alt_21644, 0)
                    __unvisited_alt_21660_size_21747 = glam_size(_unvisited_alt_21660, 0)
                    __frontier_alt_21644_size_21748 = glam_size(_frontier_alt_21644, 1)
                    _G_size_21749 = glam_size(G, 0)
                    __unvisited_alt_21660_stored_21751 = glam_dimension_size(_unvisited_alt_21660, 1)
                    __frontier_21620_est_21752 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_21620_use_dense_21743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21743, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d9cc720d4dc3448db2a6bfa8b0058eff(__frontier_alt_21644_size_21746, __unvisited_alt_21660_size_21747, __frontier_alt_21644_size_21748, _G_size_21749, _G_stored_21750, __unvisited_alt_21660_stored_21751, ___frontier_21620_alt_21708_size_21744, ___frontier_21620_alt_21708_size_21745, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_est_21752, __frontier_21620_use_dense_21743)
                    ___frontier_21620_alt_21708_size_21744 = glam_release!(___frontier_21620_alt_21708_size_21744, glam_args)
                    ___frontier_21620_alt_21708_size_21745 = glam_release!(___frontier_21620_alt_21708_size_21745, glam_args)
                    __frontier_21620_est_21752 = glam_release!(__frontier_21620_est_21752, glam_args)
                    __frontier_alt_21644_size_21746 = glam_release!(__frontier_alt_21644_size_21746, glam_args)
                    __frontier_alt_21644_size_21748 = glam_release!(__frontier_alt_21644_size_21748, glam_args)
                    __unvisited_alt_21660_size_21747 = glam_release!(__unvisited_alt_21660_size_21747, glam_args)
                    __unvisited_alt_21660_stored_21751 = glam_release!(__unvisited_alt_21660_stored_21751, glam_args)
                    _G_size_21749 = glam_release!(_G_size_21749, glam_args)
                    if __frontier_21620_use_dense_21743[]
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
                        __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
                        __frontier_21620_alt_21708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_21644, 0), finch_size(G, 1), ))
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_21620_alt_21708_nnz_count_21712_local_24749 = Finch.Scalar{0, Int64}(0)
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21620_alt_21708_nnz_count_21712, ) = kernel_9f1d3d8680804011b0b894f4b12523e8(_frontier_alt_21644, G, _unvisited_alt_21660, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_in_dense_21663, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, ____frontier_21620_alt_21708_nnz_count_21712_local_24749, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), finch_size(G, 1))
                        ____frontier_21620_alt_21708_nnz_count_21712_local_24749 = glam_release!(____frontier_21620_alt_21708_nnz_count_21712_local_24749, glam_args)
                        __frontier_21620_use_dense_21743 = glam_release!(__frontier_21620_use_dense_21743, glam_args)
                        ___frontier_21620_alt_21708_stored_21753 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
                        ___frontier_21620_alt_21708_stored_21754 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
                        ___frontier_21620_alt_21708_size_21755 = glam_size(__frontier_21620_alt_21708, 0)
                        ___frontier_21620_alt_21708_size_21756 = glam_size(__frontier_21620_alt_21708, 1)
                        __frontier_21620_use_dense_21743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_21620_to_sparse_21757 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_to_sparse_21757, __frontier_21620_use_dense_21743, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8eb7595cda448a694af028808ea4dd6(___frontier_21620_alt_21708_stored_21753, ___frontier_21620_alt_21708_stored_21754, ___frontier_21620_alt_21708_size_21755, ___frontier_21620_alt_21708_size_21756, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_use_dense_21743, __frontier_21620_to_sparse_21757)
                        ___frontier_21620_alt_21708_size_21755 = glam_release!(___frontier_21620_alt_21708_size_21755, glam_args)
                        ___frontier_21620_alt_21708_size_21756 = glam_release!(___frontier_21620_alt_21708_size_21756, glam_args)
                        ___frontier_21620_alt_21708_stored_21753 = glam_release!(___frontier_21620_alt_21708_stored_21753, glam_args)
                        ___frontier_21620_alt_21708_stored_21754 = glam_release!(___frontier_21620_alt_21708_stored_21754, glam_args)
                        if __frontier_21620_to_sparse_21757[]
                            __frontier_21620_to_sparse_21757 = glam_release!(__frontier_21620_to_sparse_21757, glam_args)
                            _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                            _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21743, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75359536a8834c0eb7e5b6a0ec710189(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_use_dense_21743, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                        else
                            __frontier_21620_to_sparse_21757 = glam_release!(__frontier_21620_to_sparse_21757, glam_args)
                        end
                    else
                        _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                        _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_21644, 0), finch_size(G, 1), ))
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21743, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e5895117c8244615ba9d8f7986196b10(_frontier_alt_21644, G, _unvisited_alt_21660, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21743, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _unvisited_in_dense_21663, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), finch_size(G, 1))
                    end
                    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed6adc697f64df4ae656b9447fd7400(__frontier_21620_use_dense_21743, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_in_dense_21711)
                    __frontier_21620_use_dense_21743 = glam_release!(__frontier_21620_use_dense_21743, glam_args)
                else
                    _push_pull_condition_21643 = glam_release!(_push_pull_condition_21643, glam_args)
                    ___frontier_21620_alt_21708_size_21759 = glam_size(__frontier_21620_alt_21708, 0)
                    ___frontier_21620_alt_21708_size_21760 = glam_size(__frontier_21620_alt_21708, 1)
                    __frontier_alt_21644_size_21761 = glam_size(_frontier_alt_21644, 0)
                    __unvisited_alt_21660_size_21762 = glam_size(_unvisited_alt_21660, 0)
                    __G_T_21631_size_21763 = glam_size(_G_T_21631, 0)
                    __unvisited_alt_21660_stored_21764 = glam_dimension_size(_unvisited_alt_21660, 1)
                    __frontier_alt_21644_size_21765 = glam_size(_frontier_alt_21644, 1)
                    __frontier_21620_est_21767 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_21620_use_dense_21758 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21758, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6ced97160b1447aababc85102e6e4adb(__frontier_alt_21644_size_21761, __unvisited_alt_21660_size_21762, __G_T_21631_size_21763, __unvisited_alt_21660_stored_21764, __frontier_alt_21644_size_21765, __G_T_21631_stored_21766, ___frontier_21620_alt_21708_size_21759, ___frontier_21620_alt_21708_size_21760, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_est_21767, __frontier_21620_use_dense_21758)
                    ___frontier_21620_alt_21708_size_21759 = glam_release!(___frontier_21620_alt_21708_size_21759, glam_args)
                    ___frontier_21620_alt_21708_size_21760 = glam_release!(___frontier_21620_alt_21708_size_21760, glam_args)
                    __G_T_21631_size_21763 = glam_release!(__G_T_21631_size_21763, glam_args)
                    __frontier_21620_est_21767 = glam_release!(__frontier_21620_est_21767, glam_args)
                    __frontier_alt_21644_size_21761 = glam_release!(__frontier_alt_21644_size_21761, glam_args)
                    __frontier_alt_21644_size_21765 = glam_release!(__frontier_alt_21644_size_21765, glam_args)
                    __unvisited_alt_21660_size_21762 = glam_release!(__unvisited_alt_21660_size_21762, glam_args)
                    __unvisited_alt_21660_stored_21764 = glam_release!(__unvisited_alt_21660_stored_21764, glam_args)
                    if __frontier_21620_use_dense_21758[]
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
                        __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
                        __frontier_21620_alt_21708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_21644, 0), finch_size(_G_T_21631, 0), ))
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_25190 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_21620_alt_21708_nnz_count_21712_local_25277 = Finch.Scalar{0, Int64}(0)
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21620_alt_21708_nnz_count_21712, ) = kernel_4f4025733c524bccaa9bb2e4818d93a8(_frontier_alt_21644, _G_T_21631, _unvisited_alt_21660, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, _short_circuit_25190, ____frontier_21620_alt_21708_nnz_count_21712_local_25277, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), finch_size(_G_T_21631, 0))
                        ____frontier_21620_alt_21708_nnz_count_21712_local_25277 = glam_release!(____frontier_21620_alt_21708_nnz_count_21712_local_25277, glam_args)
                        __frontier_21620_use_dense_21758 = glam_release!(__frontier_21620_use_dense_21758, glam_args)
                        _short_circuit_25190 = glam_release!(_short_circuit_25190, glam_args)
                        ___frontier_21620_alt_21708_stored_21768 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
                        ___frontier_21620_alt_21708_stored_21769 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
                        ___frontier_21620_alt_21708_size_21770 = glam_size(__frontier_21620_alt_21708, 0)
                        ___frontier_21620_alt_21708_size_21771 = glam_size(__frontier_21620_alt_21708, 1)
                        __frontier_21620_use_dense_21758 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_21620_to_sparse_21772 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_to_sparse_21772, __frontier_21620_use_dense_21758, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8eb7595cda448a694af028808ea4dd6(___frontier_21620_alt_21708_stored_21768, ___frontier_21620_alt_21708_stored_21769, ___frontier_21620_alt_21708_size_21770, ___frontier_21620_alt_21708_size_21771, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_use_dense_21758, __frontier_21620_to_sparse_21772)
                        ___frontier_21620_alt_21708_size_21770 = glam_release!(___frontier_21620_alt_21708_size_21770, glam_args)
                        ___frontier_21620_alt_21708_size_21771 = glam_release!(___frontier_21620_alt_21708_size_21771, glam_args)
                        ___frontier_21620_alt_21708_stored_21768 = glam_release!(___frontier_21620_alt_21708_stored_21768, glam_args)
                        ___frontier_21620_alt_21708_stored_21769 = glam_release!(___frontier_21620_alt_21708_stored_21769, glam_args)
                        if __frontier_21620_to_sparse_21772[]
                            __frontier_21620_to_sparse_21772 = glam_release!(__frontier_21620_to_sparse_21772, glam_args)
                            _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                            _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21758, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75359536a8834c0eb7e5b6a0ec710189(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_use_dense_21758, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                        else
                            __frontier_21620_to_sparse_21772 = glam_release!(__frontier_21620_to_sparse_21772, glam_args)
                        end
                    else
                        _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                        _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_21644, 0), finch_size(_G_T_21631, 0), ))
                        _short_circuit_25280 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21758, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ea32c04844da440d9d3eff668189c977(_frontier_alt_21644, _G_T_21631, _unvisited_alt_21660, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21758, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, _short_circuit_25280, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), finch_size(_G_T_21631, 0))
                        _short_circuit_25280 = glam_release!(_short_circuit_25280, glam_args)
                    end
                    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed6adc697f64df4ae656b9447fd7400(__frontier_21620_use_dense_21758, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_in_dense_21711)
                    __frontier_21620_use_dense_21758 = glam_release!(__frontier_21620_use_dense_21758, glam_args)
                end
            end
        else
            _frontier_in_dense_21647 = glam_release!(_frontier_in_dense_21647, glam_args)
            _init_arg_21627 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_21627_local_22373 = Finch.Scalar{0, Int64}(0)
            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12c46d8e855844a4987a13a360aa1733(paths, frontier, d, H, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, W, bc_update, nS0, unvisited, upd, _init_arg_21627, __init_arg_21627_local_22373, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_21627_local_22373 = glam_release!(__init_arg_21627_local_22373, glam_args)
            _init_arg_21627 = glam_release!(_init_arg_21627, glam_args)
            if _unvisited_in_dense_21663[]
                _unvisited_in_dense_21663 = glam_release!(_unvisited_in_dense_21663, glam_args)
                _unvisited_size_21687 = glam_size(unvisited, 0)
                _unvisited_size_21688 = glam_size(unvisited, 1)
                _unvisited_stored_21689 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                _unvisited_stored_21690 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                _unvisited_est_21691 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_21686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7de9c2dae76146b9981b441244092535(_unvisited_stored_21689, _unvisited_stored_21690, _unvisited_size_21687, _unvisited_size_21688, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_21691, _unvisited_use_dense_21686)
                _unvisited_est_21691 = glam_release!(_unvisited_est_21691, glam_args)
                _unvisited_size_21687 = glam_release!(_unvisited_size_21687, glam_args)
                _unvisited_size_21688 = glam_release!(_unvisited_size_21688, glam_args)
                _unvisited_stored_21689 = glam_release!(_unvisited_stored_21689, glam_args)
                _unvisited_stored_21690 = glam_release!(_unvisited_stored_21690, glam_args)
                if _unvisited_use_dense_21686[]
                    _unvisited_nnz_delta_25794 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_25794_local_25880 = Finch.Scalar{0, Int64}(0)
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_21664, ) = kernel_831d04af8b70440bb6219676607f655a(unvisited, frontier, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_21664, _unvisited_nnz_delta_25794, __unvisited_nnz_delta_25794_local_25880, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_25794_local_25880 = glam_release!(__unvisited_nnz_delta_25794_local_25880, glam_args)
                    _unvisited_nnz_delta_25794 = glam_release!(_unvisited_nnz_delta_25794, glam_args)
                    _unvisited_use_dense_21686 = glam_release!(_unvisited_use_dense_21686, glam_args)
                    _unvisited_stored_21692 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                    _unvisited_stored_21693 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                    _unvisited_size_21694 = glam_size(unvisited, 0)
                    _unvisited_size_21695 = glam_size(unvisited, 1)
                    _unvisited_use_dense_21686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_21696 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_to_sparse_21696, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c3a0611168224a2ea1a78690b9fa244b(_unvisited_stored_21692, _unvisited_stored_21693, _unvisited_size_21694, _unvisited_size_21695, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_21686, _unvisited_to_sparse_21696)
                    _unvisited_size_21694 = glam_release!(_unvisited_size_21694, glam_args)
                    _unvisited_size_21695 = glam_release!(_unvisited_size_21695, glam_args)
                    _unvisited_stored_21692 = glam_release!(_unvisited_stored_21692, glam_args)
                    _unvisited_stored_21693 = glam_release!(_unvisited_stored_21693, glam_args)
                    if _unvisited_to_sparse_21696[]
                        _unvisited_to_sparse_21696 = glam_release!(_unvisited_to_sparse_21696, glam_args)
                        _unvisited_alt_21660 = glam_release!(_unvisited_alt_21660, glam_args)
                        _unvisited_alt_21660 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f0c5b9e9865a4e3185bd028532cd8da6(unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21660, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_21696 = glam_release!(_unvisited_to_sparse_21696, glam_args)
                    end
                else
                    _unvisited_alt_21660 = glam_release!(_unvisited_alt_21660, glam_args)
                    _unvisited_alt_21660 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2414ee8a11dc440eaeecc614233dc3e5(unvisited, frontier, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_use_dense_21686, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_21660, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_21663 = glam_release!(_unvisited_in_dense_21663, glam_args)
                _unvisited_size_21697 = glam_size(unvisited, 0)
                _unvisited_size_21698 = glam_size(unvisited, 1)
                __unvisited_alt_21660_stored_21699 = glam_dimension_size(_unvisited_alt_21660, 0)
                __unvisited_alt_21660_stored_21700 = glam_dimension_size(_unvisited_alt_21660, 1)
                _unvisited_est_21701 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_21686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7de9c2dae76146b9981b441244092535(__unvisited_alt_21660_stored_21699, __unvisited_alt_21660_stored_21700, _unvisited_size_21697, _unvisited_size_21698, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_21701, _unvisited_use_dense_21686)
                __unvisited_alt_21660_stored_21699 = glam_release!(__unvisited_alt_21660_stored_21699, glam_args)
                __unvisited_alt_21660_stored_21700 = glam_release!(__unvisited_alt_21660_stored_21700, glam_args)
                _unvisited_est_21701 = glam_release!(_unvisited_est_21701, glam_args)
                _unvisited_size_21697 = glam_release!(_unvisited_size_21697, glam_args)
                _unvisited_size_21698 = glam_release!(_unvisited_size_21698, glam_args)
                if _unvisited_use_dense_21686[]
                    _unvisited_nnz_count_21664 = glam_release!(_unvisited_nnz_count_21664, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_21660, 0), finch_size(_unvisited_alt_21660, 1), ))
                    _unvisited_nnz_count_21664 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_21664_local_26304 = Finch.Scalar{0, Int64}(0)
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_21664, ) = kernel_6bbf49ba4cf24cfdaac13712adcd3184(_unvisited_alt_21660, frontier, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_21664, __unvisited_nnz_count_21664_local_26304, finch_size(_unvisited_alt_21660, 0), finch_size(_unvisited_alt_21660, 1))
                    __unvisited_nnz_count_21664_local_26304 = glam_release!(__unvisited_nnz_count_21664_local_26304, glam_args)
                    _unvisited_use_dense_21686 = glam_release!(_unvisited_use_dense_21686, glam_args)
                    _unvisited_stored_21702 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                    _unvisited_stored_21703 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                    _unvisited_size_21704 = glam_size(unvisited, 0)
                    _unvisited_size_21705 = glam_size(unvisited, 1)
                    _unvisited_use_dense_21686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_21706 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_to_sparse_21706, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c3a0611168224a2ea1a78690b9fa244b(_unvisited_stored_21702, _unvisited_stored_21703, _unvisited_size_21704, _unvisited_size_21705, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_21686, _unvisited_to_sparse_21706)
                    _unvisited_size_21704 = glam_release!(_unvisited_size_21704, glam_args)
                    _unvisited_size_21705 = glam_release!(_unvisited_size_21705, glam_args)
                    _unvisited_stored_21702 = glam_release!(_unvisited_stored_21702, glam_args)
                    _unvisited_stored_21703 = glam_release!(_unvisited_stored_21703, glam_args)
                    if _unvisited_to_sparse_21706[]
                        _unvisited_to_sparse_21706 = glam_release!(_unvisited_to_sparse_21706, glam_args)
                        _unvisited_alt_21660 = glam_release!(_unvisited_alt_21660, glam_args)
                        _unvisited_alt_21660 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f0c5b9e9865a4e3185bd028532cd8da6(unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_21660, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_21706 = glam_release!(_unvisited_to_sparse_21706, glam_args)
                    end
                else
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0fa82528186d42698fed7159b4aa35bd(_unvisited_alt_21660, frontier, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_use_dense_21686, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_21660, 0), finch_size(_unvisited_alt_21660, 1))
                end
            end
            _unvisited_in_dense_21663 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, _unvisited_use_dense_21686, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c19a18cf5f814b9e9a7d5638b2d67185(_unvisited_use_dense_21686, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_21663)
            _frontier_stored_21632 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_21686[]
                _unvisited_use_dense_21686 = glam_release!(_unvisited_use_dense_21686, glam_args)
                _unvisited_stored_21633 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                _frontier_stored_21634 = glam_dimension_size(frontier, 1)
                _G_size_21635 = glam_size(G, 0)
                _unvisited_stored_21637 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                __G_T_21631_size_21638 = glam_size(_G_T_21631, 0)
                _frontier_size_21640 = glam_size(frontier, 1)
                _push_pull_cost_21641 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_21642 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_21643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _push_pull_condition_21643, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_63e27bf7ce3544848e879ae38b4868c1(_frontier_stored_21632, _unvisited_stored_21633, _frontier_stored_21634, _G_size_21635, _G_stored_21636, _unvisited_stored_21637, __G_T_21631_size_21638, __G_T_21631_stored_21639, _frontier_size_21640, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_21641, _push_pull_cost_21642, _push_pull_condition_21643)
                __G_T_21631_size_21638 = glam_release!(__G_T_21631_size_21638, glam_args)
                _G_size_21635 = glam_release!(_G_size_21635, glam_args)
                _frontier_size_21640 = glam_release!(_frontier_size_21640, glam_args)
                _frontier_stored_21632 = glam_release!(_frontier_stored_21632, glam_args)
                _frontier_stored_21634 = glam_release!(_frontier_stored_21634, glam_args)
                _push_pull_cost_21641 = glam_release!(_push_pull_cost_21641, glam_args)
                _push_pull_cost_21642 = glam_release!(_push_pull_cost_21642, glam_args)
                _unvisited_stored_21633 = glam_release!(_unvisited_stored_21633, glam_args)
                _unvisited_stored_21637 = glam_release!(_unvisited_stored_21637, glam_args)
                if _push_pull_condition_21643[]
                    _push_pull_condition_21643 = glam_release!(_push_pull_condition_21643, glam_args)
                    ___frontier_21620_alt_21708_size_21774 = glam_size(__frontier_21620_alt_21708, 0)
                    ___frontier_21620_alt_21708_size_21775 = glam_size(__frontier_21620_alt_21708, 1)
                    _frontier_stored_21776 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_21777 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                    _frontier_stored_21778 = glam_dimension_size(frontier, 1)
                    _G_size_21779 = glam_size(G, 0)
                    _unvisited_stored_21781 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                    __frontier_21620_est_21782 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_21620_use_dense_21773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21773, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_61fa8ce749254757a9c29daeb2f2f76f(_frontier_stored_21776, _unvisited_stored_21777, _frontier_stored_21778, _G_size_21779, _G_stored_21780, _unvisited_stored_21781, ___frontier_21620_alt_21708_size_21774, ___frontier_21620_alt_21708_size_21775, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_est_21782, __frontier_21620_use_dense_21773)
                    ___frontier_21620_alt_21708_size_21774 = glam_release!(___frontier_21620_alt_21708_size_21774, glam_args)
                    ___frontier_21620_alt_21708_size_21775 = glam_release!(___frontier_21620_alt_21708_size_21775, glam_args)
                    __frontier_21620_est_21782 = glam_release!(__frontier_21620_est_21782, glam_args)
                    _G_size_21779 = glam_release!(_G_size_21779, glam_args)
                    _frontier_stored_21776 = glam_release!(_frontier_stored_21776, glam_args)
                    _frontier_stored_21778 = glam_release!(_frontier_stored_21778, glam_args)
                    _unvisited_stored_21777 = glam_release!(_unvisited_stored_21777, glam_args)
                    _unvisited_stored_21781 = glam_release!(_unvisited_stored_21781, glam_args)
                    if __frontier_21620_use_dense_21773[]
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
                        __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
                        __frontier_21620_alt_21708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_21620_alt_21708_nnz_count_21712_local_26840 = Finch.Scalar{0, Int64}(0)
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21620_alt_21708_nnz_count_21712, ) = kernel_f1af165e72f34e49a64f735400523c7b(frontier, G, unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, H, W, bc_update, d, nS0, paths, upd, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, ____frontier_21620_alt_21708_nnz_count_21712_local_26840, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_21620_alt_21708_nnz_count_21712_local_26840 = glam_release!(____frontier_21620_alt_21708_nnz_count_21712_local_26840, glam_args)
                        __frontier_21620_use_dense_21773 = glam_release!(__frontier_21620_use_dense_21773, glam_args)
                        ___frontier_21620_alt_21708_stored_21783 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
                        ___frontier_21620_alt_21708_stored_21784 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
                        ___frontier_21620_alt_21708_size_21785 = glam_size(__frontier_21620_alt_21708, 0)
                        ___frontier_21620_alt_21708_size_21786 = glam_size(__frontier_21620_alt_21708, 1)
                        __frontier_21620_use_dense_21773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_21620_to_sparse_21787 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_to_sparse_21787, __frontier_21620_use_dense_21773, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8eb7595cda448a694af028808ea4dd6(___frontier_21620_alt_21708_stored_21783, ___frontier_21620_alt_21708_stored_21784, ___frontier_21620_alt_21708_size_21785, ___frontier_21620_alt_21708_size_21786, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_use_dense_21773, __frontier_21620_to_sparse_21787)
                        ___frontier_21620_alt_21708_size_21785 = glam_release!(___frontier_21620_alt_21708_size_21785, glam_args)
                        ___frontier_21620_alt_21708_size_21786 = glam_release!(___frontier_21620_alt_21708_size_21786, glam_args)
                        ___frontier_21620_alt_21708_stored_21783 = glam_release!(___frontier_21620_alt_21708_stored_21783, glam_args)
                        ___frontier_21620_alt_21708_stored_21784 = glam_release!(___frontier_21620_alt_21708_stored_21784, glam_args)
                        if __frontier_21620_to_sparse_21787[]
                            __frontier_21620_to_sparse_21787 = glam_release!(__frontier_21620_to_sparse_21787, glam_args)
                            _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                            _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21773, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75359536a8834c0eb7e5b6a0ec710189(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_use_dense_21773, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                        else
                            __frontier_21620_to_sparse_21787 = glam_release!(__frontier_21620_to_sparse_21787, glam_args)
                        end
                    else
                        _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                        _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21773, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c0c46dbffae84868b0ddf98154e29bf2(frontier, G, unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21773, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, H, W, bc_update, d, nS0, paths, upd, _frontier_21620, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed6adc697f64df4ae656b9447fd7400(__frontier_21620_use_dense_21773, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_in_dense_21711)
                    __frontier_21620_use_dense_21773 = glam_release!(__frontier_21620_use_dense_21773, glam_args)
                else
                    _push_pull_condition_21643 = glam_release!(_push_pull_condition_21643, glam_args)
                    ___frontier_21620_alt_21708_size_21789 = glam_size(__frontier_21620_alt_21708, 0)
                    ___frontier_21620_alt_21708_size_21790 = glam_size(__frontier_21620_alt_21708, 1)
                    _frontier_stored_21791 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_21792 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 0)
                    __G_T_21631_size_21793 = glam_size(_G_T_21631, 0)
                    _unvisited_stored_21794 = glam_nnz(unvisited, _unvisited_nnz_count_21664, 1)
                    _frontier_stored_21795 = glam_dimension_size(frontier, 1)
                    _frontier_size_21797 = glam_size(frontier, 1)
                    __frontier_21620_est_21798 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_21620_use_dense_21788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21788, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ed33314128204840ade3ed0c14775860(_frontier_stored_21791, _unvisited_stored_21792, __G_T_21631_size_21793, _unvisited_stored_21794, _frontier_stored_21795, __G_T_21631_stored_21796, _frontier_size_21797, ___frontier_21620_alt_21708_size_21789, ___frontier_21620_alt_21708_size_21790, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_est_21798, __frontier_21620_use_dense_21788)
                    ___frontier_21620_alt_21708_size_21789 = glam_release!(___frontier_21620_alt_21708_size_21789, glam_args)
                    ___frontier_21620_alt_21708_size_21790 = glam_release!(___frontier_21620_alt_21708_size_21790, glam_args)
                    __G_T_21631_size_21793 = glam_release!(__G_T_21631_size_21793, glam_args)
                    __frontier_21620_est_21798 = glam_release!(__frontier_21620_est_21798, glam_args)
                    _frontier_size_21797 = glam_release!(_frontier_size_21797, glam_args)
                    _frontier_stored_21791 = glam_release!(_frontier_stored_21791, glam_args)
                    _frontier_stored_21795 = glam_release!(_frontier_stored_21795, glam_args)
                    _unvisited_stored_21792 = glam_release!(_unvisited_stored_21792, glam_args)
                    _unvisited_stored_21794 = glam_release!(_unvisited_stored_21794, glam_args)
                    if __frontier_21620_use_dense_21788[]
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
                        __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
                        __frontier_21620_alt_21708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_21631, 0), ))
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_27283 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_21620_alt_21708_nnz_count_21712_local_27370 = Finch.Scalar{0, Int64}(0)
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21620_alt_21708_nnz_count_21712, ) = kernel_e32ec5c86d3c448889ac8d6c06266adb(frontier, _G_T_21631, unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, upd, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, _short_circuit_27283, ____frontier_21620_alt_21708_nnz_count_21712_local_27370, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_21631, 0))
                        ____frontier_21620_alt_21708_nnz_count_21712_local_27370 = glam_release!(____frontier_21620_alt_21708_nnz_count_21712_local_27370, glam_args)
                        __frontier_21620_use_dense_21788 = glam_release!(__frontier_21620_use_dense_21788, glam_args)
                        _short_circuit_27283 = glam_release!(_short_circuit_27283, glam_args)
                        ___frontier_21620_alt_21708_stored_21799 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
                        ___frontier_21620_alt_21708_stored_21800 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
                        ___frontier_21620_alt_21708_size_21801 = glam_size(__frontier_21620_alt_21708, 0)
                        ___frontier_21620_alt_21708_size_21802 = glam_size(__frontier_21620_alt_21708, 1)
                        __frontier_21620_use_dense_21788 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_21620_to_sparse_21803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_to_sparse_21803, __frontier_21620_use_dense_21788, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8eb7595cda448a694af028808ea4dd6(___frontier_21620_alt_21708_stored_21799, ___frontier_21620_alt_21708_stored_21800, ___frontier_21620_alt_21708_size_21801, ___frontier_21620_alt_21708_size_21802, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_use_dense_21788, __frontier_21620_to_sparse_21803)
                        ___frontier_21620_alt_21708_size_21801 = glam_release!(___frontier_21620_alt_21708_size_21801, glam_args)
                        ___frontier_21620_alt_21708_size_21802 = glam_release!(___frontier_21620_alt_21708_size_21802, glam_args)
                        ___frontier_21620_alt_21708_stored_21799 = glam_release!(___frontier_21620_alt_21708_stored_21799, glam_args)
                        ___frontier_21620_alt_21708_stored_21800 = glam_release!(___frontier_21620_alt_21708_stored_21800, glam_args)
                        if __frontier_21620_to_sparse_21803[]
                            __frontier_21620_to_sparse_21803 = glam_release!(__frontier_21620_to_sparse_21803, glam_args)
                            _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                            _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21788, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75359536a8834c0eb7e5b6a0ec710189(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_use_dense_21788, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                        else
                            __frontier_21620_to_sparse_21803 = glam_release!(__frontier_21620_to_sparse_21803, glam_args)
                        end
                    else
                        _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                        _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_21631, 0), ))
                        _short_circuit_27373 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21788, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3218299b5b014ea7924a4bb73b114e13(frontier, _G_T_21631, unvisited, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21788, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, upd, _frontier_21620, _short_circuit_27373, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_21631, 0))
                        _short_circuit_27373 = glam_release!(_short_circuit_27373, glam_args)
                    end
                    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed6adc697f64df4ae656b9447fd7400(__frontier_21620_use_dense_21788, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_in_dense_21711)
                    __frontier_21620_use_dense_21788 = glam_release!(__frontier_21620_use_dense_21788, glam_args)
                end
            else
                _unvisited_use_dense_21686 = glam_release!(_unvisited_use_dense_21686, glam_args)
                _unvisited_stored_21633 = glam_dimension_size(_unvisited_alt_21660, 0)
                _frontier_stored_21634 = glam_dimension_size(frontier, 1)
                _G_size_21635 = glam_size(G, 0)
                _unvisited_stored_21637 = glam_dimension_size(_unvisited_alt_21660, 1)
                __G_T_21631_size_21638 = glam_size(_G_T_21631, 0)
                _frontier_size_21640 = glam_size(frontier, 1)
                _push_pull_cost_21641 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_21642 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_21643 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _push_pull_condition_21643, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_63e27bf7ce3544848e879ae38b4868c1(_frontier_stored_21632, _unvisited_stored_21633, _frontier_stored_21634, _G_size_21635, _G_stored_21636, _unvisited_stored_21637, __G_T_21631_size_21638, __G_T_21631_stored_21639, _frontier_size_21640, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_21641, _push_pull_cost_21642, _push_pull_condition_21643)
                __G_T_21631_size_21638 = glam_release!(__G_T_21631_size_21638, glam_args)
                _G_size_21635 = glam_release!(_G_size_21635, glam_args)
                _frontier_size_21640 = glam_release!(_frontier_size_21640, glam_args)
                _frontier_stored_21632 = glam_release!(_frontier_stored_21632, glam_args)
                _frontier_stored_21634 = glam_release!(_frontier_stored_21634, glam_args)
                _push_pull_cost_21641 = glam_release!(_push_pull_cost_21641, glam_args)
                _push_pull_cost_21642 = glam_release!(_push_pull_cost_21642, glam_args)
                _unvisited_stored_21633 = glam_release!(_unvisited_stored_21633, glam_args)
                _unvisited_stored_21637 = glam_release!(_unvisited_stored_21637, glam_args)
                if _push_pull_condition_21643[]
                    _push_pull_condition_21643 = glam_release!(_push_pull_condition_21643, glam_args)
                    ___frontier_21620_alt_21708_size_21805 = glam_size(__frontier_21620_alt_21708, 0)
                    ___frontier_21620_alt_21708_size_21806 = glam_size(__frontier_21620_alt_21708, 1)
                    _frontier_stored_21807 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_21660_size_21808 = glam_size(_unvisited_alt_21660, 0)
                    _frontier_stored_21809 = glam_dimension_size(frontier, 1)
                    _G_size_21810 = glam_size(G, 0)
                    __unvisited_alt_21660_stored_21812 = glam_dimension_size(_unvisited_alt_21660, 1)
                    __frontier_21620_est_21813 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_21620_use_dense_21804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21804, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5d4e325ecc2c4d09904b1b26283d7505(_frontier_stored_21807, __unvisited_alt_21660_size_21808, _frontier_stored_21809, _G_size_21810, _G_stored_21811, __unvisited_alt_21660_stored_21812, ___frontier_21620_alt_21708_size_21805, ___frontier_21620_alt_21708_size_21806, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_est_21813, __frontier_21620_use_dense_21804)
                    ___frontier_21620_alt_21708_size_21805 = glam_release!(___frontier_21620_alt_21708_size_21805, glam_args)
                    ___frontier_21620_alt_21708_size_21806 = glam_release!(___frontier_21620_alt_21708_size_21806, glam_args)
                    __frontier_21620_est_21813 = glam_release!(__frontier_21620_est_21813, glam_args)
                    __unvisited_alt_21660_size_21808 = glam_release!(__unvisited_alt_21660_size_21808, glam_args)
                    __unvisited_alt_21660_stored_21812 = glam_release!(__unvisited_alt_21660_stored_21812, glam_args)
                    _G_size_21810 = glam_release!(_G_size_21810, glam_args)
                    _frontier_stored_21807 = glam_release!(_frontier_stored_21807, glam_args)
                    _frontier_stored_21809 = glam_release!(_frontier_stored_21809, glam_args)
                    if __frontier_21620_use_dense_21804[]
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
                        __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
                        __frontier_21620_alt_21708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_21620_alt_21708_nnz_count_21712_local_27999 = Finch.Scalar{0, Int64}(0)
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21620_alt_21708_nnz_count_21712, ) = kernel_78cc198f04af4d34a047e22169b6c3e9(frontier, G, _unvisited_alt_21660, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_in_dense_21663, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, ____frontier_21620_alt_21708_nnz_count_21712_local_27999, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_21620_alt_21708_nnz_count_21712_local_27999 = glam_release!(____frontier_21620_alt_21708_nnz_count_21712_local_27999, glam_args)
                        __frontier_21620_use_dense_21804 = glam_release!(__frontier_21620_use_dense_21804, glam_args)
                        ___frontier_21620_alt_21708_stored_21814 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
                        ___frontier_21620_alt_21708_stored_21815 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
                        ___frontier_21620_alt_21708_size_21816 = glam_size(__frontier_21620_alt_21708, 0)
                        ___frontier_21620_alt_21708_size_21817 = glam_size(__frontier_21620_alt_21708, 1)
                        __frontier_21620_use_dense_21804 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_21620_to_sparse_21818 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_to_sparse_21818, __frontier_21620_use_dense_21804, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8eb7595cda448a694af028808ea4dd6(___frontier_21620_alt_21708_stored_21814, ___frontier_21620_alt_21708_stored_21815, ___frontier_21620_alt_21708_size_21816, ___frontier_21620_alt_21708_size_21817, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_use_dense_21804, __frontier_21620_to_sparse_21818)
                        ___frontier_21620_alt_21708_size_21816 = glam_release!(___frontier_21620_alt_21708_size_21816, glam_args)
                        ___frontier_21620_alt_21708_size_21817 = glam_release!(___frontier_21620_alt_21708_size_21817, glam_args)
                        ___frontier_21620_alt_21708_stored_21814 = glam_release!(___frontier_21620_alt_21708_stored_21814, glam_args)
                        ___frontier_21620_alt_21708_stored_21815 = glam_release!(___frontier_21620_alt_21708_stored_21815, glam_args)
                        if __frontier_21620_to_sparse_21818[]
                            __frontier_21620_to_sparse_21818 = glam_release!(__frontier_21620_to_sparse_21818, glam_args)
                            _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                            _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21804, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75359536a8834c0eb7e5b6a0ec710189(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_use_dense_21804, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                        else
                            __frontier_21620_to_sparse_21818 = glam_release!(__frontier_21620_to_sparse_21818, glam_args)
                        end
                    else
                        _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                        _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21804, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0705e402df944c1ba7491d5127d53430(frontier, G, _unvisited_alt_21660, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21804, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_in_dense_21663, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_21620, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed6adc697f64df4ae656b9447fd7400(__frontier_21620_use_dense_21804, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_in_dense_21711)
                    __frontier_21620_use_dense_21804 = glam_release!(__frontier_21620_use_dense_21804, glam_args)
                else
                    _push_pull_condition_21643 = glam_release!(_push_pull_condition_21643, glam_args)
                    ___frontier_21620_alt_21708_size_21820 = glam_size(__frontier_21620_alt_21708, 0)
                    ___frontier_21620_alt_21708_size_21821 = glam_size(__frontier_21620_alt_21708, 1)
                    _frontier_stored_21822 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_21660_size_21823 = glam_size(_unvisited_alt_21660, 0)
                    __G_T_21631_size_21824 = glam_size(_G_T_21631, 0)
                    __unvisited_alt_21660_stored_21825 = glam_dimension_size(_unvisited_alt_21660, 1)
                    _frontier_stored_21826 = glam_dimension_size(frontier, 1)
                    _frontier_size_21828 = glam_size(frontier, 1)
                    __frontier_21620_est_21829 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_21620_use_dense_21819 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21819, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ad92ad6f5fd94afc855c1f27ef29d723(_frontier_stored_21822, __unvisited_alt_21660_size_21823, __G_T_21631_size_21824, __unvisited_alt_21660_stored_21825, _frontier_stored_21826, __G_T_21631_stored_21827, _frontier_size_21828, ___frontier_21620_alt_21708_size_21820, ___frontier_21620_alt_21708_size_21821, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_est_21829, __frontier_21620_use_dense_21819)
                    ___frontier_21620_alt_21708_size_21820 = glam_release!(___frontier_21620_alt_21708_size_21820, glam_args)
                    ___frontier_21620_alt_21708_size_21821 = glam_release!(___frontier_21620_alt_21708_size_21821, glam_args)
                    __G_T_21631_size_21824 = glam_release!(__G_T_21631_size_21824, glam_args)
                    __frontier_21620_est_21829 = glam_release!(__frontier_21620_est_21829, glam_args)
                    __unvisited_alt_21660_size_21823 = glam_release!(__unvisited_alt_21660_size_21823, glam_args)
                    __unvisited_alt_21660_stored_21825 = glam_release!(__unvisited_alt_21660_stored_21825, glam_args)
                    _frontier_size_21828 = glam_release!(_frontier_size_21828, glam_args)
                    _frontier_stored_21822 = glam_release!(_frontier_stored_21822, glam_args)
                    _frontier_stored_21826 = glam_release!(_frontier_stored_21826, glam_args)
                    if __frontier_21620_use_dense_21819[]
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
                        __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
                        __frontier_21620_alt_21708 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_21631, 0), ))
                        ___frontier_21620_alt_21708_nnz_count_21712 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_28442 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_21620_alt_21708_nnz_count_21712_local_28529 = Finch.Scalar{0, Int64}(0)
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_21620_alt_21708_nnz_count_21712, ) = kernel_20978025a0db42318b1a5b7563c8cdec(frontier, _G_T_21631, _unvisited_alt_21660, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, _short_circuit_28442, ____frontier_21620_alt_21708_nnz_count_21712_local_28529, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_21631, 0))
                        ____frontier_21620_alt_21708_nnz_count_21712_local_28529 = glam_release!(____frontier_21620_alt_21708_nnz_count_21712_local_28529, glam_args)
                        __frontier_21620_use_dense_21819 = glam_release!(__frontier_21620_use_dense_21819, glam_args)
                        _short_circuit_28442 = glam_release!(_short_circuit_28442, glam_args)
                        ___frontier_21620_alt_21708_stored_21830 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
                        ___frontier_21620_alt_21708_stored_21831 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
                        ___frontier_21620_alt_21708_size_21832 = glam_size(__frontier_21620_alt_21708, 0)
                        ___frontier_21620_alt_21708_size_21833 = glam_size(__frontier_21620_alt_21708, 1)
                        __frontier_21620_use_dense_21819 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_21620_to_sparse_21834 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_to_sparse_21834, __frontier_21620_use_dense_21819, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a8eb7595cda448a694af028808ea4dd6(___frontier_21620_alt_21708_stored_21830, ___frontier_21620_alt_21708_stored_21831, ___frontier_21620_alt_21708_size_21832, ___frontier_21620_alt_21708_size_21833, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_use_dense_21819, __frontier_21620_to_sparse_21834)
                        ___frontier_21620_alt_21708_size_21832 = glam_release!(___frontier_21620_alt_21708_size_21832, glam_args)
                        ___frontier_21620_alt_21708_size_21833 = glam_release!(___frontier_21620_alt_21708_size_21833, glam_args)
                        ___frontier_21620_alt_21708_stored_21830 = glam_release!(___frontier_21620_alt_21708_stored_21830, glam_args)
                        ___frontier_21620_alt_21708_stored_21831 = glam_release!(___frontier_21620_alt_21708_stored_21831, glam_args)
                        if __frontier_21620_to_sparse_21834[]
                            __frontier_21620_to_sparse_21834 = glam_release!(__frontier_21620_to_sparse_21834, glam_args)
                            _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                            _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21819, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_75359536a8834c0eb7e5b6a0ec710189(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_use_dense_21819, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_21620, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                        else
                            __frontier_21620_to_sparse_21834 = glam_release!(__frontier_21620_to_sparse_21834, glam_args)
                        end
                    else
                        _frontier_21620 = glam_release!(_frontier_21620, glam_args)
                        _frontier_21620 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_21631, 0), ))
                        _short_circuit_28532 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21819, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a927afd5406a481ba13f6d9a12449a29(frontier, _G_T_21631, _unvisited_alt_21660, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_use_dense_21819, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_21620, _short_circuit_28532, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_21631, 0))
                        _short_circuit_28532 = glam_release!(_short_circuit_28532, glam_args)
                    end
                    __frontier_21620_in_dense_21711 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ed6adc697f64df4ae656b9447fd7400(__frontier_21620_use_dense_21819, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_21620_in_dense_21711)
                    __frontier_21620_use_dense_21819 = glam_release!(__frontier_21620_use_dense_21819, glam_args)
                end
            end
        end
        __frontier_alt_21644_size_21650 = glam_size(_frontier_alt_21644, 0)
        __frontier_alt_21644_size_21651 = glam_size(_frontier_alt_21644, 1)
        if __frontier_21620_in_dense_21711[]
            __frontier_21620_stored_21652 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 0)
            __frontier_21620_stored_21653 = glam_nnz(__frontier_21620_alt_21708, ___frontier_21620_alt_21708_nnz_count_21712, 1)
            _frontier_est_21654 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_21649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c96d4d2e078e449d96e6f3ecdeba8f6a(__frontier_21620_stored_21652, __frontier_21620_stored_21653, __frontier_alt_21644_size_21650, __frontier_alt_21644_size_21651, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_21654, _frontier_use_dense_21649)
            __frontier_21620_stored_21652 = glam_release!(__frontier_21620_stored_21652, glam_args)
            __frontier_21620_stored_21653 = glam_release!(__frontier_21620_stored_21653, glam_args)
            __frontier_alt_21644_size_21650 = glam_release!(__frontier_alt_21644_size_21650, glam_args)
            __frontier_alt_21644_size_21651 = glam_release!(__frontier_alt_21644_size_21651, glam_args)
            _frontier_est_21654 = glam_release!(_frontier_est_21654, glam_args)
            if _frontier_use_dense_21649[]
                __frontier_alt_21644_nnz_count_21648 = glam_release!(__frontier_alt_21644_nnz_count_21648, glam_args)
                _frontier_alt_21644 = glam_release!(_frontier_alt_21644, glam_args)
                _frontier_alt_21644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                __frontier_alt_21644_nnz_count_21648 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_21644_nnz_count_21648_local_29139 = Finch.Scalar{0, Int64}(0)
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_21644_nnz_count_21648, ) = kernel_3420ddfb65f84bec823b37b5afaa9b94(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, ___frontier_alt_21644_nnz_count_21648_local_29139, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                ___frontier_alt_21644_nnz_count_21648_local_29139 = glam_release!(___frontier_alt_21644_nnz_count_21648_local_29139, glam_args)
                _frontier_use_dense_21649 = glam_release!(_frontier_use_dense_21649, glam_args)
                __frontier_alt_21644_stored_21655 = glam_nnz(_frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, 0)
                __frontier_alt_21644_stored_21656 = glam_nnz(_frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, 1)
                __frontier_alt_21644_size_21657 = glam_size(_frontier_alt_21644, 0)
                __frontier_alt_21644_size_21658 = glam_size(_frontier_alt_21644, 1)
                _frontier_use_dense_21649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_21659 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_to_sparse_21659, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ccebdf4989764ca8a011669789735ae7(__frontier_alt_21644_stored_21655, __frontier_alt_21644_stored_21656, __frontier_alt_21644_size_21657, __frontier_alt_21644_size_21658, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_21649, _frontier_to_sparse_21659)
                __frontier_alt_21644_size_21657 = glam_release!(__frontier_alt_21644_size_21657, glam_args)
                __frontier_alt_21644_size_21658 = glam_release!(__frontier_alt_21644_size_21658, glam_args)
                __frontier_alt_21644_stored_21655 = glam_release!(__frontier_alt_21644_stored_21655, glam_args)
                __frontier_alt_21644_stored_21656 = glam_release!(__frontier_alt_21644_stored_21656, glam_args)
                if _frontier_to_sparse_21659[]
                    _frontier_to_sparse_21659 = glam_release!(_frontier_to_sparse_21659, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6f2afb2324e749e6845c55f47abc8e3e(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
                else
                    _frontier_to_sparse_21659 = glam_release!(_frontier_to_sparse_21659, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1), ))
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6f2afb2324e749e6845c55f47abc8e3e(__frontier_21620_alt_21708, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_21620_alt_21708, 0), finch_size(__frontier_21620_alt_21708, 1))
            end
        else
            __frontier_21620_stored_21652 = glam_dimension_size(_frontier_21620, 0)
            __frontier_21620_stored_21653 = glam_dimension_size(_frontier_21620, 1)
            _frontier_est_21654 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_21649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c96d4d2e078e449d96e6f3ecdeba8f6a(__frontier_21620_stored_21652, __frontier_21620_stored_21653, __frontier_alt_21644_size_21650, __frontier_alt_21644_size_21651, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_21654, _frontier_use_dense_21649)
            __frontier_21620_stored_21652 = glam_release!(__frontier_21620_stored_21652, glam_args)
            __frontier_21620_stored_21653 = glam_release!(__frontier_21620_stored_21653, glam_args)
            __frontier_alt_21644_size_21650 = glam_release!(__frontier_alt_21644_size_21650, glam_args)
            __frontier_alt_21644_size_21651 = glam_release!(__frontier_alt_21644_size_21651, glam_args)
            _frontier_est_21654 = glam_release!(_frontier_est_21654, glam_args)
            if _frontier_use_dense_21649[]
                __frontier_alt_21644_nnz_count_21648 = glam_release!(__frontier_alt_21644_nnz_count_21648, glam_args)
                _frontier_alt_21644 = glam_release!(_frontier_alt_21644, glam_args)
                _frontier_alt_21644 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_21620, 0), finch_size(_frontier_21620, 1), ))
                __frontier_alt_21644_nnz_count_21648 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_21644_nnz_count_21648_local_29583 = Finch.Scalar{0, Int64}(0)
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_21644_nnz_count_21648, ) = kernel_3c5c261c1b884a8c941c0151b52c0174(_frontier_21620, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, ___frontier_alt_21644_nnz_count_21648_local_29583, finch_size(_frontier_21620, 0), finch_size(_frontier_21620, 1))
                ___frontier_alt_21644_nnz_count_21648_local_29583 = glam_release!(___frontier_alt_21644_nnz_count_21648_local_29583, glam_args)
                _frontier_use_dense_21649 = glam_release!(_frontier_use_dense_21649, glam_args)
                __frontier_alt_21644_stored_21655 = glam_nnz(_frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, 0)
                __frontier_alt_21644_stored_21656 = glam_nnz(_frontier_alt_21644, __frontier_alt_21644_nnz_count_21648, 1)
                __frontier_alt_21644_size_21657 = glam_size(_frontier_alt_21644, 0)
                __frontier_alt_21644_size_21658 = glam_size(_frontier_alt_21644, 1)
                _frontier_use_dense_21649 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_21659 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_to_sparse_21659, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ccebdf4989764ca8a011669789735ae7(__frontier_alt_21644_stored_21655, __frontier_alt_21644_stored_21656, __frontier_alt_21644_size_21657, __frontier_alt_21644_size_21658, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_21649, _frontier_to_sparse_21659)
                __frontier_alt_21644_size_21657 = glam_release!(__frontier_alt_21644_size_21657, glam_args)
                __frontier_alt_21644_size_21658 = glam_release!(__frontier_alt_21644_size_21658, glam_args)
                __frontier_alt_21644_stored_21655 = glam_release!(__frontier_alt_21644_stored_21655, glam_args)
                __frontier_alt_21644_stored_21656 = glam_release!(__frontier_alt_21644_stored_21656, glam_args)
                if _frontier_to_sparse_21659[]
                    _frontier_to_sparse_21659 = glam_release!(_frontier_to_sparse_21659, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1), ))
                    (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b3578ea39fa84a93bc8f8157b75f6ba9(_frontier_alt_21644, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1))
                else
                    _frontier_to_sparse_21659 = glam_release!(_frontier_to_sparse_21659, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_21620, 0), finch_size(_frontier_21620, 1), ))
                (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_78ca69c9319e4ff9898a3c162fbb5bb1(_frontier_21620, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_alt_21644, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_21620, 0), finch_size(_frontier_21620, 1))
            end
        end
        _frontier_in_dense_21647 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _frontier_use_dense_21649, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_27068ec406c443edb7502b29f4feb644(_frontier_use_dense_21649, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_21647)
        if _frontier_use_dense_21649[]
            _frontier_use_dense_21649 = glam_release!(_frontier_use_dense_21649, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_29936 = Finch.Scalar{false, Bool}(false)
            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_67ceeecd12f240d2a54f978443a62482(_frontier_alt_21644, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_29936, finch_size(_frontier_alt_21644, 0), finch_size(_frontier_alt_21644, 1))
            _nonempty_local_29936 = glam_release!(_nonempty_local_29936, glam_args)
        else
            _frontier_use_dense_21649 = glam_release!(_frontier_use_dense_21649, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_30026 = Finch.Scalar{false, Bool}(false)
            (__G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_0492f39069d54efcbe96b5cd681aa13a(frontier, __G_T_21631_stored_21639, __G_T_21631_stored_21736, __G_T_21631_stored_21766, __G_T_21631_stored_21796, __G_T_21631_stored_21827, __frontier_21620_alt_21708, __frontier_21620_in_dense_21711, _G_T_21631, _G_stored_21636, _G_stored_21720, _G_stored_21750, _G_stored_21780, _G_stored_21811, _frontier_21620, _frontier_alt_21644, _frontier_in_dense_21647, _unvisited_alt_21660, _unvisited_in_dense_21663, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_30026, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_30026 = glam_release!(_nonempty_local_30026, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_21620_alt_21708_nnz_count_21712 = glam_release!(___frontier_21620_alt_21708_nnz_count_21712, glam_args)
    __G_T_21631_stored_21639 = glam_release!(__G_T_21631_stored_21639, glam_args)
    __G_T_21631_stored_21736 = glam_release!(__G_T_21631_stored_21736, glam_args)
    __G_T_21631_stored_21766 = glam_release!(__G_T_21631_stored_21766, glam_args)
    __G_T_21631_stored_21796 = glam_release!(__G_T_21631_stored_21796, glam_args)
    __G_T_21631_stored_21827 = glam_release!(__G_T_21631_stored_21827, glam_args)
    __frontier_21620_alt_21708 = glam_release!(__frontier_21620_alt_21708, glam_args)
    __frontier_alt_21644_nnz_count_21648 = glam_release!(__frontier_alt_21644_nnz_count_21648, glam_args)
    _G_T_21631 = glam_release!(_G_T_21631, glam_args)
    _G_stored_21636 = glam_release!(_G_stored_21636, glam_args)
    _G_stored_21720 = glam_release!(_G_stored_21720, glam_args)
    _G_stored_21750 = glam_release!(_G_stored_21750, glam_args)
    _G_stored_21780 = glam_release!(_G_stored_21780, glam_args)
    _G_stored_21811 = glam_release!(_G_stored_21811, glam_args)
    _frontier_21620 = glam_release!(_frontier_21620, glam_args)
    _frontier_alt_21644 = glam_release!(_frontier_alt_21644, glam_args)
    _unvisited_alt_21660 = glam_release!(_unvisited_alt_21660, glam_args)
    _unvisited_nnz_count_21664 = glam_release!(_unvisited_nnz_count_21664, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_21647[]
        _frontier_in_dense_21647 = glam_release!(_frontier_in_dense_21647, glam_args)
    else
        _frontier_in_dense_21647 = glam_release!(_frontier_in_dense_21647, glam_args)
    end
    _unvisited_in_alt_21707 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_21620_in_dense_21711, _unvisited_in_alt_21707, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7f2f62a5306a454082a16e7cb2c49c32(_unvisited_in_dense_21663, __frontier_21620_in_dense_21711, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_21707)
    _unvisited_in_dense_21663 = glam_release!(_unvisited_in_dense_21663, glam_args)
    if _unvisited_in_alt_21707[]
        _unvisited_in_alt_21707 = glam_release!(_unvisited_in_alt_21707, glam_args)
    else
        _unvisited_in_alt_21707 = glam_release!(_unvisited_in_alt_21707, glam_args)
    end
    if __frontier_21620_in_dense_21711[]
        __frontier_21620_in_dense_21711 = glam_release!(__frontier_21620_in_dense_21711, glam_args)
    else
        __frontier_21620_in_dense_21711 = glam_release!(__frontier_21620_in_dense_21711, glam_args)
    end
    _condition_21628 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_21628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c24f6f1af59c4165a280eda8896377af(bc_update, d, G, H, W, nS0, paths, upd, _condition_21628, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_21836 = glam_size(W, 0)
    _init_arg_21837 = glam_size(W, 1)
    _W_alt_21835 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21836[]) * Int(_init_arg_21837[]))), Int(_init_arg_21837[])), Int(_init_arg_21836[])))
    _init_arg_21836 = glam_release!(_init_arg_21836, glam_args)
    _init_arg_21837 = glam_release!(_init_arg_21837, glam_args)
    __W_alt_21835_nnz_count_21839 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_21835_nnz_count_21839 = glam_release!(__W_alt_21835_nnz_count_21839, glam_args)
    _W_in_dense_21838 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_21835, _W_in_dense_21838, _condition_21628, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a2655471af344e96b2973fa192c6cc2c(_W_alt_21835, _condition_21628, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_21838)
    _init_arg_21852 = glam_size(upd, 0)
    _init_arg_21853 = glam_size(upd, 1)
    _upd_alt_21851 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_21852[]) * Int(_init_arg_21853[]))), Int(_init_arg_21853[])), Int(_init_arg_21852[])))
    _init_arg_21852 = glam_release!(_init_arg_21852, glam_args)
    _init_arg_21853 = glam_release!(_init_arg_21853, glam_args)
    __upd_alt_21851_nnz_count_21855 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_21851_nnz_count_21855 = glam_release!(__upd_alt_21851_nnz_count_21855, glam_args)
    _upd_in_dense_21854 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_21835, _W_in_dense_21838, _condition_21628, _upd_alt_21851, _upd_in_dense_21854, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f2de81c54e044555a6ebb63182e6f2eb(_W_alt_21835, _W_in_dense_21838, _condition_21628, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21854)
    while _condition_21628[]
        _condition_21628 = glam_release!(_condition_21628, glam_args)
        _H_size_21615 = glam_size(H, 1)
        _W_in_dense_21838 = glam_release!(_W_in_dense_21838, glam_args)
        _upd_in_dense_21854 = glam_release!(_upd_in_dense_21854, glam_args)
        _H_size_21616 = glam_size(H, 2)
        _H_slice_21614 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_21616[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_21615[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_21615[])))
        _init_arg_21629 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_21629_local_30226 = Finch.Scalar{0, Int64}(0)
        (_H_size_21615, _H_size_21616, _H_slice_21614, _W_alt_21835, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a5547f2d0ddb4dc89b560bcb0821fd61(d, _H_slice_21614, H, _H_size_21615, _H_size_21616, _W_alt_21835, _upd_alt_21851, G, W, bc_update, nS0, paths, upd, _init_arg_21629, __init_arg_21629_local_30226, finch_size(H, 1), finch_size(H, 2))
        __init_arg_21629_local_30226 = glam_release!(__init_arg_21629_local_30226, glam_args)
        _init_arg_21629 = glam_release!(_init_arg_21629, glam_args)
        __W_alt_21835_size_21841 = glam_size(_W_alt_21835, 0)
        __W_alt_21835_size_21842 = glam_size(_W_alt_21835, 1)
        __H_slice_21614_stored_21843 = glam_dimension_size(_H_slice_21614, 0)
        __H_slice_21614_stored_21844 = glam_dimension_size(_H_slice_21614, 1)
        _W_est_21845 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_21840 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_21615, _H_size_21616, _H_slice_21614, _W_alt_21835, _W_use_dense_21840, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b1ed4f238f61457fb40b6703245d39c9(__H_slice_21614_stored_21843, __H_slice_21614_stored_21844, __W_alt_21835_size_21841, __W_alt_21835_size_21842, _H_size_21615, _H_size_21616, _H_slice_21614, _W_alt_21835, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _W_est_21845, _W_use_dense_21840)
        __H_slice_21614_stored_21843 = glam_release!(__H_slice_21614_stored_21843, glam_args)
        __H_slice_21614_stored_21844 = glam_release!(__H_slice_21614_stored_21844, glam_args)
        __W_alt_21835_size_21841 = glam_release!(__W_alt_21835_size_21841, glam_args)
        __W_alt_21835_size_21842 = glam_release!(__W_alt_21835_size_21842, glam_args)
        _W_est_21845 = glam_release!(_W_est_21845, glam_args)
        if _W_use_dense_21840[]
            _W_alt_21835 = glam_release!(_W_alt_21835, glam_args)
            _W_alt_21835 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_21614, 0), finch_size(_H_slice_21614, 1), ))
            __W_alt_21835_nnz_count_21839 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_21835_nnz_count_21839_local_30335 = Finch.Scalar{0, Int64}(0)
            (_H_size_21615, _H_size_21616, _W_alt_21835, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_21835_nnz_count_21839, ) = kernel_236447dbaa0c4918adac325311cfd793(_H_slice_21614, bc_update, paths, _H_size_21615, _H_size_21616, _upd_alt_21851, G, H, W, d, nS0, upd, _W_alt_21835, __W_alt_21835_nnz_count_21839, ___W_alt_21835_nnz_count_21839_local_30335, finch_size(_H_slice_21614, 0), finch_size(_H_slice_21614, 1))
            ___W_alt_21835_nnz_count_21839_local_30335 = glam_release!(___W_alt_21835_nnz_count_21839_local_30335, glam_args)
            _H_slice_21614 = glam_release!(_H_slice_21614, glam_args)
            _W_use_dense_21840 = glam_release!(_W_use_dense_21840, glam_args)
            __W_alt_21835_stored_21846 = glam_nnz(_W_alt_21835, __W_alt_21835_nnz_count_21839, 0)
            __W_alt_21835_stored_21847 = glam_nnz(_W_alt_21835, __W_alt_21835_nnz_count_21839, 1)
            __W_alt_21835_nnz_count_21839 = glam_release!(__W_alt_21835_nnz_count_21839, glam_args)
            __W_alt_21835_size_21848 = glam_size(_W_alt_21835, 0)
            __W_alt_21835_size_21849 = glam_size(_W_alt_21835, 1)
            _W_use_dense_21840 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_21850 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_21615, _H_size_21616, _W_alt_21835, _W_to_sparse_21850, _W_use_dense_21840, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d82e94577ad949379dccb7c662bdc1d6(__W_alt_21835_stored_21846, __W_alt_21835_stored_21847, __W_alt_21835_size_21848, __W_alt_21835_size_21849, _H_size_21615, _H_size_21616, _W_alt_21835, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_21840, _W_to_sparse_21850)
            __W_alt_21835_size_21848 = glam_release!(__W_alt_21835_size_21848, glam_args)
            __W_alt_21835_size_21849 = glam_release!(__W_alt_21835_size_21849, glam_args)
            __W_alt_21835_stored_21846 = glam_release!(__W_alt_21835_stored_21846, glam_args)
            __W_alt_21835_stored_21847 = glam_release!(__W_alt_21835_stored_21847, glam_args)
            if _W_to_sparse_21850[]
                _W_to_sparse_21850 = glam_release!(_W_to_sparse_21850, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_21835, 0), finch_size(_W_alt_21835, 1), ))
                (_H_size_21615, _H_size_21616, _W_alt_21835, _W_use_dense_21840, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6d343298d9b84c0a9dab0e7bf0394145(_W_alt_21835, _H_size_21615, _H_size_21616, _W_use_dense_21840, _upd_alt_21851, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_21835, 0), finch_size(_W_alt_21835, 1))
            else
                _W_to_sparse_21850 = glam_release!(_W_to_sparse_21850, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_21614, 0), finch_size(_H_slice_21614, 1), ))
            (_H_size_21615, _H_size_21616, _W_alt_21835, _W_use_dense_21840, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fb0698ec9bbc4fcb9f4676ed4d8d3b07(_H_slice_21614, bc_update, paths, _H_size_21615, _H_size_21616, _W_alt_21835, _W_use_dense_21840, _upd_alt_21851, G, H, d, nS0, upd, W, finch_size(_H_slice_21614, 0), finch_size(_H_slice_21614, 1))
            _H_slice_21614 = glam_release!(_H_slice_21614, glam_args)
        end
        _W_in_dense_21838 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_21615, _H_size_21616, _W_alt_21835, _W_in_dense_21838, _W_use_dense_21840, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1898102e1eed4c89a92e932dced6a290(_W_use_dense_21840, _H_size_21615, _H_size_21616, _W_alt_21835, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_21838)
        _H_slice_21617 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_21616[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_21615[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_21615[])))
        _H_size_21615 = glam_release!(_H_size_21615, glam_args)
        _H_size_21616 = glam_release!(_H_size_21616, glam_args)
        _init_arg_21630 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_21630_local_30579 = Finch.Scalar{0, Int64}(0)
        (_H_slice_21617, _W_alt_21835, _W_in_dense_21838, _W_use_dense_21840, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ce269aedaeb74e1eb6bcb012c8ebda45(d, _H_slice_21617, H, _W_alt_21835, _W_in_dense_21838, _W_use_dense_21840, _upd_alt_21851, G, W, bc_update, nS0, paths, upd, _init_arg_21630, __init_arg_21630_local_30579, finch_size(H, 1), finch_size(H, 2))
        __init_arg_21630_local_30579 = glam_release!(__init_arg_21630_local_30579, glam_args)
        _init_arg_21630 = glam_release!(_init_arg_21630, glam_args)
        if _W_use_dense_21840[]
            _W_use_dense_21840 = glam_release!(_W_use_dense_21840, glam_args)
            __upd_alt_21851_size_21857 = glam_size(_upd_alt_21851, 0)
            __upd_alt_21851_size_21858 = glam_size(_upd_alt_21851, 1)
            __H_slice_21617_stored_21859 = glam_dimension_size(_H_slice_21617, 0)
            __H_slice_21617_stored_21860 = glam_dimension_size(_H_slice_21617, 1)
            _upd_est_21861 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_21856 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_21617, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_use_dense_21856, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d642ece9a27d4be0a8cae9dc65f0410e(__H_slice_21617_stored_21859, __H_slice_21617_stored_21860, __upd_alt_21851_size_21857, __upd_alt_21851_size_21858, _H_slice_21617, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_21861, _upd_use_dense_21856)
            __H_slice_21617_stored_21859 = glam_release!(__H_slice_21617_stored_21859, glam_args)
            __H_slice_21617_stored_21860 = glam_release!(__H_slice_21617_stored_21860, glam_args)
            __upd_alt_21851_size_21857 = glam_release!(__upd_alt_21851_size_21857, glam_args)
            __upd_alt_21851_size_21858 = glam_release!(__upd_alt_21851_size_21858, glam_args)
            _upd_est_21861 = glam_release!(_upd_est_21861, glam_args)
            if _upd_use_dense_21856[]
                _upd_alt_21851 = glam_release!(_upd_alt_21851, glam_args)
                _upd_alt_21851 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_21617, 0), finch_size(_H_slice_21617, 1), ))
                __upd_alt_21851_nnz_count_21855 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_21851_nnz_count_21855_local_30687 = Finch.Scalar{0, Int64}(0)
                (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_21851_nnz_count_21855, ) = kernel_4d90ad63a18a4667a14d19f785b86db5(_H_slice_21617, G, _W_alt_21835, _W_in_dense_21838, H, W, bc_update, d, nS0, paths, upd, _upd_alt_21851, __upd_alt_21851_nnz_count_21855, ___upd_alt_21851_nnz_count_21855_local_30687, finch_size(_H_slice_21617, 0), finch_size(_H_slice_21617, 1), finch_size(G, 1))
                ___upd_alt_21851_nnz_count_21855_local_30687 = glam_release!(___upd_alt_21851_nnz_count_21855_local_30687, glam_args)
                _H_slice_21617 = glam_release!(_H_slice_21617, glam_args)
                _upd_use_dense_21856 = glam_release!(_upd_use_dense_21856, glam_args)
                __upd_alt_21851_stored_21862 = glam_nnz(_upd_alt_21851, __upd_alt_21851_nnz_count_21855, 0)
                __upd_alt_21851_stored_21863 = glam_nnz(_upd_alt_21851, __upd_alt_21851_nnz_count_21855, 1)
                __upd_alt_21851_nnz_count_21855 = glam_release!(__upd_alt_21851_nnz_count_21855, glam_args)
                __upd_alt_21851_size_21864 = glam_size(_upd_alt_21851, 0)
                __upd_alt_21851_size_21865 = glam_size(_upd_alt_21851, 1)
                _upd_use_dense_21856 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_21866 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_to_sparse_21866, _upd_use_dense_21856, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9a6c660204dd46338dd4698416dd44d0(__upd_alt_21851_stored_21862, __upd_alt_21851_stored_21863, __upd_alt_21851_size_21864, __upd_alt_21851_size_21865, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_21856, _upd_to_sparse_21866)
                __upd_alt_21851_size_21864 = glam_release!(__upd_alt_21851_size_21864, glam_args)
                __upd_alt_21851_size_21865 = glam_release!(__upd_alt_21851_size_21865, glam_args)
                __upd_alt_21851_stored_21862 = glam_release!(__upd_alt_21851_stored_21862, glam_args)
                __upd_alt_21851_stored_21863 = glam_release!(__upd_alt_21851_stored_21863, glam_args)
                if _upd_to_sparse_21866[]
                    _upd_to_sparse_21866 = glam_release!(_upd_to_sparse_21866, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_21851, 0), finch_size(_upd_alt_21851, 1), ))
                    (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_use_dense_21856, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e38817cefd44456b99b2afe2ecfe98fe(_upd_alt_21851, _W_alt_21835, _W_in_dense_21838, _upd_use_dense_21856, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_21851, 0), finch_size(_upd_alt_21851, 1))
                else
                    _upd_to_sparse_21866 = glam_release!(_upd_to_sparse_21866, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_21617, 0), finch_size(_H_slice_21617, 1), ))
                (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_use_dense_21856, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1688acd18915457bbc9cd6af692b8fc7(_H_slice_21617, G, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_use_dense_21856, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_21617, 0), finch_size(_H_slice_21617, 1), finch_size(G, 1))
                _H_slice_21617 = glam_release!(_H_slice_21617, glam_args)
            end
            _upd_in_dense_21854 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_in_dense_21854, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_be53c7062ce5497b914efe55d2ee6886(_upd_use_dense_21856, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21854)
            _upd_use_dense_21856 = glam_release!(_upd_use_dense_21856, glam_args)
        else
            _W_use_dense_21840 = glam_release!(_W_use_dense_21840, glam_args)
            __upd_alt_21851_size_21868 = glam_size(_upd_alt_21851, 0)
            __upd_alt_21851_size_21869 = glam_size(_upd_alt_21851, 1)
            __H_slice_21617_stored_21870 = glam_dimension_size(_H_slice_21617, 0)
            __H_slice_21617_stored_21871 = glam_dimension_size(_H_slice_21617, 1)
            _upd_est_21872 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_21867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_21617, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_use_dense_21867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d642ece9a27d4be0a8cae9dc65f0410e(__H_slice_21617_stored_21870, __H_slice_21617_stored_21871, __upd_alt_21851_size_21868, __upd_alt_21851_size_21869, _H_slice_21617, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_21872, _upd_use_dense_21867)
            __H_slice_21617_stored_21870 = glam_release!(__H_slice_21617_stored_21870, glam_args)
            __H_slice_21617_stored_21871 = glam_release!(__H_slice_21617_stored_21871, glam_args)
            __upd_alt_21851_size_21868 = glam_release!(__upd_alt_21851_size_21868, glam_args)
            __upd_alt_21851_size_21869 = glam_release!(__upd_alt_21851_size_21869, glam_args)
            _upd_est_21872 = glam_release!(_upd_est_21872, glam_args)
            if _upd_use_dense_21867[]
                _upd_alt_21851 = glam_release!(_upd_alt_21851, glam_args)
                _upd_alt_21851 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_21617, 0), finch_size(_H_slice_21617, 1), ))
                __upd_alt_21851_nnz_count_21855 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_21851_nnz_count_21855_local_30980 = Finch.Scalar{0, Int64}(0)
                (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_21851_nnz_count_21855, ) = kernel_8b02fea59ba243d4b72c7e7bb9b3d0f3(_H_slice_21617, G, W, _W_alt_21835, _W_in_dense_21838, H, bc_update, d, nS0, paths, upd, _upd_alt_21851, __upd_alt_21851_nnz_count_21855, ___upd_alt_21851_nnz_count_21855_local_30980, finch_size(_H_slice_21617, 0), finch_size(_H_slice_21617, 1), finch_size(G, 1))
                ___upd_alt_21851_nnz_count_21855_local_30980 = glam_release!(___upd_alt_21851_nnz_count_21855_local_30980, glam_args)
                _H_slice_21617 = glam_release!(_H_slice_21617, glam_args)
                _upd_use_dense_21867 = glam_release!(_upd_use_dense_21867, glam_args)
                __upd_alt_21851_stored_21873 = glam_nnz(_upd_alt_21851, __upd_alt_21851_nnz_count_21855, 0)
                __upd_alt_21851_stored_21874 = glam_nnz(_upd_alt_21851, __upd_alt_21851_nnz_count_21855, 1)
                __upd_alt_21851_nnz_count_21855 = glam_release!(__upd_alt_21851_nnz_count_21855, glam_args)
                __upd_alt_21851_size_21875 = glam_size(_upd_alt_21851, 0)
                __upd_alt_21851_size_21876 = glam_size(_upd_alt_21851, 1)
                _upd_use_dense_21867 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_21877 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_to_sparse_21877, _upd_use_dense_21867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9a6c660204dd46338dd4698416dd44d0(__upd_alt_21851_stored_21873, __upd_alt_21851_stored_21874, __upd_alt_21851_size_21875, __upd_alt_21851_size_21876, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_21867, _upd_to_sparse_21877)
                __upd_alt_21851_size_21875 = glam_release!(__upd_alt_21851_size_21875, glam_args)
                __upd_alt_21851_size_21876 = glam_release!(__upd_alt_21851_size_21876, glam_args)
                __upd_alt_21851_stored_21873 = glam_release!(__upd_alt_21851_stored_21873, glam_args)
                __upd_alt_21851_stored_21874 = glam_release!(__upd_alt_21851_stored_21874, glam_args)
                if _upd_to_sparse_21877[]
                    _upd_to_sparse_21877 = glam_release!(_upd_to_sparse_21877, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_21851, 0), finch_size(_upd_alt_21851, 1), ))
                    (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_use_dense_21867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e38817cefd44456b99b2afe2ecfe98fe(_upd_alt_21851, _W_alt_21835, _W_in_dense_21838, _upd_use_dense_21867, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_21851, 0), finch_size(_upd_alt_21851, 1))
                else
                    _upd_to_sparse_21877 = glam_release!(_upd_to_sparse_21877, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_21617, 0), finch_size(_H_slice_21617, 1), ))
                (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_use_dense_21867, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9b2ec61f821f4e89b208bfd281638fe5(_H_slice_21617, G, W, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_use_dense_21867, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_21617, 0), finch_size(_H_slice_21617, 1), finch_size(G, 1))
                _H_slice_21617 = glam_release!(_H_slice_21617, glam_args)
            end
            _upd_in_dense_21854 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_in_dense_21854, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_be53c7062ce5497b914efe55d2ee6886(_upd_use_dense_21867, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_21854)
            _upd_use_dense_21867 = glam_release!(_upd_use_dense_21867, glam_args)
        end
        if _upd_in_dense_21854[]
            (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_in_dense_21854, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_970e7f92deff4b8cabec2dd74a0a38e4(bc_update, _upd_alt_21851, paths, _W_alt_21835, _W_in_dense_21838, _upd_in_dense_21854, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_in_dense_21854, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_03791ca024f643ef8c8d122594cb2ebf(bc_update, upd, paths, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_in_dense_21854, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_21625 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_21628 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_21835, _W_in_dense_21838, _condition_21628, _upd_alt_21851, _upd_in_dense_21854, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bb7e591815a84aab87e553a6d0b2c413(d, _W_alt_21835, _W_in_dense_21838, _upd_alt_21851, _upd_in_dense_21854, G, H, W, bc_update, nS0, paths, upd, _d_21625, _condition_21628)
    end
    _condition_21628 = glam_release!(_condition_21628, glam_args)
    _W_alt_21835 = glam_release!(_W_alt_21835, glam_args)
    _upd_alt_21851 = glam_release!(_upd_alt_21851, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_21838[]
        _W_in_dense_21838 = glam_release!(_W_in_dense_21838, glam_args)
    else
        _W_in_dense_21838 = glam_release!(_W_in_dense_21838, glam_args)
    end
    if _upd_in_dense_21854[]
        _upd_in_dense_21854 = glam_release!(_upd_in_dense_21854, glam_args)
    else
        _upd_in_dense_21854 = glam_release!(_upd_in_dense_21854, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_21623 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_31314 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_a19b5771afaf4fcc9cf7dfd62fba9f6c(bc_update, nS0, centrality, _centrality_21623, _nS0_local_31314, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_31314 = glam_release!(_nS0_local_31314, glam_args)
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
