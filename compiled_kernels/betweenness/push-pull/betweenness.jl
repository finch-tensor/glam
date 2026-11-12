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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#27040 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#27040_local#27303 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#27040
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
    Finch.@finch_kernel function kernel_03ea1893c062401689232391d2f61aaf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27023 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, #G_T#27007, #G_stored#27012, #frontier#26996, #frontier_alt#27020, #frontier_in_dense#27023, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_168afbd84e484e02a54f37300bfa0c57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 2
# arguments: ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27023 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, #G_T#27007, #G_stored#27012, #frontier#26996, #frontier_alt#27020, #frontier_in_dense#27023, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1971fdf736494b5da9c7b64416a34b80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 3
# arguments: ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27023 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #frontier#26996, #frontier_alt#27020, #frontier_in_dense#27023, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_028f50aee58d4c24a459af06f9be2ef5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27023 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_in_dense#27023, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a350a7d8dc464268b4423b54bfd07b16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#27003 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#27003_local#27661 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1c4d216f137e42b996837222d86aec05(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#27044 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27042 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27043 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#27046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_de4bb62227a340c9a3e51eaa7f2acc54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#27040 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#27922 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#27922_local#28008 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#27040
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
    Finch.@finch_kernel function kernel_965f5eb992204213b11d51f80270375d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27049 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27050 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#27051 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_to_sparse#27051, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d33413fd5db54303a44fc1cc53bc667b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ace4347bbd684e33bb891e76009e4ead(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_bcce842fdb684018ae10e3af56ecbc89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#27036_stored#27054 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27036_stored#27055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27052 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27053 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#27056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_de4bb62227a340c9a3e51eaa7f2acc54

# block kernel 12
# arguments: #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#27040 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#27040_local#28432 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#27040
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
    Finch.@finch_kernel function kernel_1765df3de9674432a5534ad345736478(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#27057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27058 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27059 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27060 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#27061 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_to_sparse#27061, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d33413fd5db54303a44fc1cc53bc667b

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ace4347bbd684e33bb891e76009e4ead

# block kernel 15
# arguments: #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_13e8e6594d9c4f1199bca5d193891c4b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#27041 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, #unvisited_use_dense#27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_71f02f31870f449b8a35d95daf545d24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 17
# arguments: #frontier_stored#27008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27010 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27011 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_size#27014 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27016 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#27017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #push_pull_condition#27019, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0ed7ec6557e940c8b3d03f3b494e257a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 18
# arguments: ##frontier_alt#27020_size#27092 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27093 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_size#27094 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#27095 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27090 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27091 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_est#27098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27089 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27089, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_10622db516c4453ebbdaea0be50df446(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 19
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26996_alt#27084_nnz_count#27088 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#26996_alt#27084_nnz_count#27088_local#28968 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26996_alt#27084_nnz_count#27088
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
    Finch.@finch_kernel function kernel_9ee494894c234138ae52165ade4d968b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#26996_alt#27084_stored#27099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_stored#27100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27101 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27102 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_to_sparse#27103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_to_sparse#27103, ##frontier#26996_use_dense#27089, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_52d7dfe0806b4056aa7ed66cde449258(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

# block kernel 21
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27089 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27089, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c6ea541d3d8f42a797c83f84ac663d3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27089 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27089, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_059b87a601f84641bdd37ff7dd1ffc45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#26996_use_dense#27089 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c1a1712383234cbaab1d7ec00398570b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 24
# arguments: ##frontier_alt#27020_size#27107 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_size#27109 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_size#27111 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27105 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27106 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_est#27113 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27104 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27104, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f2896d9bd57b4ffc81547a47f4d5f4f5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 25
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26996_alt#27084_nnz_count#27088 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#29409 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#26996_alt#27084_nnz_count#27088_local#29496 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26996_alt#27084_nnz_count#27088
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
    Finch.@finch_kernel function kernel_c971c6ca571b4e7b9cb30879d44c3a67(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#26996_alt#27084_stored#27114 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_stored#27115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27116 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27117 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27104 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_to_sparse#27118 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_to_sparse#27118, ##frontier#26996_use_dense#27104, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_52d7dfe0806b4056aa7ed66cde449258

# block kernel 27
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27104 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27104, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c6ea541d3d8f42a797c83f84ac663d3f

# block kernel 28
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27104 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#29499 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27104, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3e8b7f6d00d8425e8fb301942f1dfb0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#26996_use_dense#27104 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c1a1712383234cbaab1d7ec00398570b

# block kernel 30
# arguments: #frontier_stored#27008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27010 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27011 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_size#27014 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27016 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#27017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #push_pull_condition#27019, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0ed7ec6557e940c8b3d03f3b494e257a

# block kernel 31
# arguments: ##frontier_alt#27020_size#27122 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#27036_size#27123 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27020_size#27124 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#27125 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27036_stored#27127 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27120 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27121 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_est#27128 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27119 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27119, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_27ab9407e35f4ebd8833e5acb65b5d24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 32
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26996_alt#27084_nnz_count#27088 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#26996_alt#27084_nnz_count#27088_local#30125 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26996_alt#27084_nnz_count#27088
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
    Finch.@finch_kernel function kernel_c8c52d8794ed4a328a1b855b081147b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#26996_alt#27084_stored#27129 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_stored#27130 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27131 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27132 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27119 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_to_sparse#27133 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_to_sparse#27133, ##frontier#26996_use_dense#27119, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_52d7dfe0806b4056aa7ed66cde449258

# block kernel 34
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27119 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27119, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c6ea541d3d8f42a797c83f84ac663d3f

# block kernel 35
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27119 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27119, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d80a6f3fe2f7489f85a9717bcf45ad3e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#26996_use_dense#27119 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c1a1712383234cbaab1d7ec00398570b

# block kernel 37
# arguments: ##frontier_alt#27020_size#27137 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#27036_size#27138 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_size#27139 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#27036_stored#27140 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_size#27141 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27135 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27136 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_est#27143 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27134 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27134, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_eed51434d025433086b7cf8fb02b8b8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 38
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26996_alt#27084_nnz_count#27088 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#30566 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#26996_alt#27084_nnz_count#27088_local#30653 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26996_alt#27084_nnz_count#27088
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
    Finch.@finch_kernel function kernel_c89cbf42ed0b4d96b1e0b7e90c8a35cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#26996_alt#27084_stored#27144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_stored#27145 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27146 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27147 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27134 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_to_sparse#27148 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_to_sparse#27148, ##frontier#26996_use_dense#27134, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_52d7dfe0806b4056aa7ed66cde449258

# block kernel 40
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27134 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27134, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c6ea541d3d8f42a797c83f84ac663d3f

# block kernel 41
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27134 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#30656 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27134, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_70f755cd70b0450cbea05f9ce78eef83(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#26996_use_dense#27134 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c1a1712383234cbaab1d7ec00398570b

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#27003 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#27003_local#27749 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5daa78e35d9643d9b34c9b234ff059bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#27065 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27063 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27064 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#27067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_de4bb62227a340c9a3e51eaa7f2acc54

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#27040 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#31170 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#31170_local#31256 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#27040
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
    Finch.@finch_kernel function kernel_afb1078decda494a866fe1b58619b3e6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#27068 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27070 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27071 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#27072 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_to_sparse#27072, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d33413fd5db54303a44fc1cc53bc667b

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ace4347bbd684e33bb891e76009e4ead

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e8b2df87d3a844b08cd8b61b46092025(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#27036_stored#27075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27036_stored#27076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27073 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27074 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#27077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_de4bb62227a340c9a3e51eaa7f2acc54

# block kernel 50
# arguments: #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#27040 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#27040_local#31680 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#27040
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
    Finch.@finch_kernel function kernel_113fa88629a24b52a6d87a29b582005f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#27078 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27079 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27080 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27081 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#27082 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_to_sparse#27082, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d33413fd5db54303a44fc1cc53bc667b

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ace4347bbd684e33bb891e76009e4ead

# block kernel 53
# arguments: #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6cdb0442bddf4e70be3586b0bffd0214(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21,v1,v22,v23,v24,v25
    end
end)

# block kernel 54
# arguments: #unvisited_use_dense#27062 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, #unvisited_use_dense#27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_71f02f31870f449b8a35d95daf545d24

# block kernel 55
# arguments: #frontier_stored#27008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27010 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27011 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_size#27014 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27016 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#27017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #push_pull_condition#27019, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0ed7ec6557e940c8b3d03f3b494e257a

# block kernel 56
# arguments: #frontier_stored#27152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27153 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27154 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27155 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27157 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27150 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27151 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_est#27158 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27149 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27149, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3943aa8501de4eed8fc5002d9257cb75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26996_alt#27084_nnz_count#27088 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#26996_alt#27084_nnz_count#27088_local#32216 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26996_alt#27084_nnz_count#27088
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
    Finch.@finch_kernel function kernel_575073994cc3479d9c945174031066d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#26996_alt#27084_stored#27159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_stored#27160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27161 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27162 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27149 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_to_sparse#27163 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_to_sparse#27163, ##frontier#26996_use_dense#27149, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_52d7dfe0806b4056aa7ed66cde449258

# block kernel 59
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27149 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27149, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c6ea541d3d8f42a797c83f84ac663d3f

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27149 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27149, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ac12873cf2ab468a9826034a41eebb21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#26996_use_dense#27149 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c1a1712383234cbaab1d7ec00398570b

# block kernel 62
# arguments: #frontier_stored#27167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27168 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_size#27169 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27170 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27171 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27173 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27165 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27166 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_est#27174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27164 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27164, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_43a872490dea47c28d4effbdb865c83d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26996_alt#27084_nnz_count#27088 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#32659 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#26996_alt#27084_nnz_count#27088_local#32746 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26996_alt#27084_nnz_count#27088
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
    Finch.@finch_kernel function kernel_4ddf89047bca4fdcb096e5155bbfc624(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#26996_alt#27084_stored#27175 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_stored#27176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27177 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27178 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27164 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_to_sparse#27179 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_to_sparse#27179, ##frontier#26996_use_dense#27164, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_52d7dfe0806b4056aa7ed66cde449258

# block kernel 65
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27164 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27164, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c6ea541d3d8f42a797c83f84ac663d3f

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27164 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#32749 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27164, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f2eb912748d3478489a8bae3ffa60797(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#26996_use_dense#27164 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c1a1712383234cbaab1d7ec00398570b

# block kernel 68
# arguments: #frontier_stored#27008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27010 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27011 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_size#27014 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27016 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#27017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27019 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #push_pull_condition#27019, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_0ed7ec6557e940c8b3d03f3b494e257a

# block kernel 69
# arguments: #frontier_stored#27183 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27036_size#27184 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#27185 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27186 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27036_stored#27188 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27181 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27182 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_est#27189 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27180 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27180, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8d921497b7c645f18ef38fc000865cc6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26996_alt#27084_nnz_count#27088 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#26996_alt#27084_nnz_count#27088_local#33375 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26996_alt#27084_nnz_count#27088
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
    Finch.@finch_kernel function kernel_6cf086e4281041f68fe5aa4983aaec3e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#26996_alt#27084_stored#27190 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_stored#27191 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27192 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27193 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27180 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_to_sparse#27194 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_to_sparse#27194, ##frontier#26996_use_dense#27180, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_52d7dfe0806b4056aa7ed66cde449258

# block kernel 72
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27180 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27180, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c6ea541d3d8f42a797c83f84ac663d3f

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27180 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27180, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8531b64b7487454db2a6e500ab6e8dd9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#26996_use_dense#27180 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c1a1712383234cbaab1d7ec00398570b

# block kernel 75
# arguments: #frontier_stored#27198 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27036_size#27199 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_size#27200 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#27036_stored#27201 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27202 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27204 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27196 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27197 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_est#27205 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27195 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27195, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f3f0a61335fb445d902be7c90d42604b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26996_alt#27084_nnz_count#27088 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#33818 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#26996_alt#27084_nnz_count#27088_local#33905 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26996_alt#27084_nnz_count#27088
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
    Finch.@finch_kernel function kernel_578a9098b340476a843bb917163b80cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#26996_alt#27084_stored#27206 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_stored#27207 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26996_alt#27084_size#27208 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26996_alt#27084_size#27209 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27195 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_to_sparse#27210 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_to_sparse#27210, ##frontier#26996_use_dense#27195, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_52d7dfe0806b4056aa7ed66cde449258

# block kernel 78
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_use_dense#27195 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27195, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c6ea541d3d8f42a797c83f84ac663d3f

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_use_dense#27195 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#33908 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_use_dense#27195, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_443e93f61f5e479ea4ee2257cb1f09b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#26996_use_dense#27195 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c1a1712383234cbaab1d7ec00398570b

# block kernel 81
# arguments: ##frontier#26996_stored#27028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_stored#27029 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_size#27026 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27020_size#27027 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#27030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_fea55f8d1b124480883478c8ce106b8b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 82
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#27020_nnz_count#27024 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#27020_nnz_count#27024_local#34515 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#27020_nnz_count#27024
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
    Finch.@finch_kernel function kernel_e6c8b002f79e4009b55e49e4df81ef8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#27020_stored#27031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_size#27033 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27020_size#27034 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#27035 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_to_sparse#27035, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ab0b3b865ca54567ad5406b76cfbab0a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 84
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5227278d2a4d4d2fa8934e5e2cec1398(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5227278d2a4d4d2fa8934e5e2cec1398

# block kernel 86
# arguments: ##frontier#26996_stored#27028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_stored#27029 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_size#27026 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27020_size#27027 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#27030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fea55f8d1b124480883478c8ce106b8b

# block kernel 87
# arguments: #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#27020_nnz_count#27024 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#27020_nnz_count#27024_local#34959 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#27020_nnz_count#27024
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
    Finch.@finch_kernel function kernel_e941ef8dd6154d0fb2b61809b6ca6d57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#27020_stored#27031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27020_size#27033 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27020_size#27034 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#27035 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_to_sparse#27035, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ab0b3b865ca54567ad5406b76cfbab0a

# block kernel 89
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a81e50cbf3f04bc38d88a73a63779543(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_39f2a3a61cc641458b82790d755bce8d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier_use_dense#27025 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27023 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_in_dense#27023, #frontier_use_dense#27025, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_231ffd40a6fe4042ae8d28b4fe9b2883(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 92
# arguments: #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27023 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35312 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_in_dense#27023, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6a921960a9bc4391be66c3eacf686ad4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27007_stored#27015 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27112 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27142 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27172 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27007_stored#27203 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26996_alt#27084 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27007 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27126 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27156 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27187 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26996 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27020 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27023 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27036 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35402 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#27007_stored#27015, ##G_T#27007_stored#27112, ##G_T#27007_stored#27142, ##G_T#27007_stored#27172, ##G_T#27007_stored#27203, ##frontier#26996_alt#27084, ##frontier#26996_in_dense#27087, #G_T#27007, #G_stored#27012, #G_stored#27096, #G_stored#27126, #G_stored#27156, #G_stored#27187, #frontier#26996, #frontier_alt#27020, #frontier_in_dense#27023, #unvisited_alt#27036, #unvisited_in_dense#27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c97136cca9774e1d8ba0e3913e2b8f05(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: #unvisited_in_dense#27039 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26996_in_dense#27087 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#27083 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#26996_in_dense#27087, #unvisited_in_alt#27083, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_944b13be76a54b40ac760dfbfe11cae9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#27004 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#27004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_336e5efb0acc4629b49d203ae4421c1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#27004 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27211, #W_in_dense#27214, #condition#27004, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3a7a2d7b72034341bc0bff95490ad540(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 97
# arguments: #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#27004 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27230 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27211, #W_in_dense#27214, #condition#27004, #upd_alt#27227, #upd_in_dense#27230, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_659617851b1f417ba136ad1d437b52a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#26991 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26992 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#27005 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#27005_local#35602 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#26991, #H_size#26992, #H_slice#26990, #W_alt#27211, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_804bd661d8804680890cde826ce62f21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#26990_stored#27219 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#26990_stored#27220 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27211_size#27217 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#27211_size#27218 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26991 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26992 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#27221 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#27216 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#26991, #H_size#26992, #H_slice#26990, #W_alt#27211, #W_use_dense#27216, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c870167015ea4dfabd93f7c10a6a9ca8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: #H_slice#26990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#26991 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26992 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#27211_nnz_count#27215 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#27211_nnz_count#27215_local#35711 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#26991, #H_size#26992, #W_alt#27211, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#27211_nnz_count#27215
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
    Finch.@finch_kernel function kernel_f923e5e95abe42f38b58d717e08d43f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#27211_stored#27222 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27211_stored#27223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27211_size#27224 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#27211_size#27225 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26991 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26992 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#27216 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#27226 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#26991, #H_size#26992, #W_alt#27211, #W_to_sparse#27226, #W_use_dense#27216, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_4b9b249a28e74513a4ad7970d48e19e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 102
# arguments: #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#26991 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26992 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#27216 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#26991, #H_size#26992, #W_alt#27211, #W_use_dense#27216, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_bca354c1f6f64840bac8a19b2f29957e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#26990 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#26991 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26992 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#27216 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#26991, #H_size#26992, #W_alt#27211, #W_use_dense#27216, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e7617348528e4fc5ad685d4d2cec1244(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#27216 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#26991 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26992 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#26991, #H_size#26992, #W_alt#27211, #W_in_dense#27214, #W_use_dense#27216, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3252893fe1244f8bb8f037db9e1c7f5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#27216 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#27006 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#27006_local#35955 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#26993, #W_alt#27211, #W_in_dense#27214, #W_use_dense#27216, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_fd670fbf837e4aa08dc8ce14d15d634b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#26993_stored#27235 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#26993_stored#27236 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27227_size#27233 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27227_size#27234 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#27237 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#27232 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#26993, #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_use_dense#27232, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_97de5cb960c44308a42b614ee47c826f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 107
# arguments: #H_slice#26993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#27227_nnz_count#27231 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#27227_nnz_count#27231_local#36063 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#27227_nnz_count#27231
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
    Finch.@finch_kernel function kernel_c453a9d3dc7947549f8c3535c804545c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#27227_stored#27238 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27227_stored#27239 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27227_size#27240 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27227_size#27241 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27232 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#27242 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_to_sparse#27242, #upd_use_dense#27232, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ac3665e3d30f409590a4e827e035b672(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 109
# arguments: #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#27232 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_use_dense#27232, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9c0230dac360459d959e137bd80e5204(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#26993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27232 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_use_dense#27232, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_85fc937e0d8d4dde9d652331f392445c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#27232 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27230 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_in_dense#27230, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_18a1deacf8f546288415bf79e881b25e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 112
# arguments: ##H_slice#26993_stored#27246 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#26993_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27227_size#27244 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27227_size#27245 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#27248 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#27243 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#26993, #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_use_dense#27243, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_97de5cb960c44308a42b614ee47c826f

# block kernel 113
# arguments: #H_slice#26993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#27227_nnz_count#27231 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#27227_nnz_count#27231_local#36356 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#27227_nnz_count#27231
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
    Finch.@finch_kernel function kernel_57864d8cd467496e92a154140553e77c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#27227_stored#27249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27227_stored#27250 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27227_size#27251 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27227_size#27252 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27243 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#27253 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_to_sparse#27253, #upd_use_dense#27243, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_ac3665e3d30f409590a4e827e035b672

# block kernel 115
# arguments: #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#27243 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_use_dense#27243, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_9c0230dac360459d959e137bd80e5204

# block kernel 116
# arguments: #H_slice#26993 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27243 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_use_dense#27243, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_483e4a0f8a0f426b8fe5b7353b752df6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#27243 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27230 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_in_dense#27230, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_18a1deacf8f546288415bf79e881b25e

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#27230 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_in_dense#27230, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_31bce765a6a74dc3adf9e7eea8326ce7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27230 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#27211, #W_in_dense#27214, #upd_alt#27227, #upd_in_dense#27230, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1b60f7e7d4c84d12baa6c74df0b5169a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27211 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27214 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27227 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27230 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#27001 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27004 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27211, #W_in_dense#27214, #condition#27004, #upd_alt#27227, #upd_in_dense#27230, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_5ca080c698864da4b181b1152f1db696(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#26999 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#36690 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_6213a5463194424fbfab64a643607317(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_27040, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_27040_local_27303, _init_arg_26997, _init_arg_26998, _frontier_26996, _G_T_27007, _G_stored_27012, __G_T_27007_stored_27015, _init_arg_27021, _init_arg_27022, _frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, _frontier_in_dense_27023, _init_arg_27037, _init_arg_27038, _unvisited_alt_27036, _unvisited_in_dense_27039, _init_arg_27085, _init_arg_27086, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, __frontier_26996_in_dense_27087, _G_stored_27096, __G_T_27007_stored_27112, _G_stored_27126, __G_T_27007_stored_27142, _G_stored_27156, __G_T_27007_stored_27172, _G_stored_27187, __G_T_27007_stored_27203, _init_arg_27003, __init_arg_27003_local_27661, _unvisited_size_27042, _unvisited_size_27043, _unvisited_stored_27044, _unvisited_stored_27045, _unvisited_est_27046, _unvisited_use_dense_27041, _unvisited_nnz_delta_27922, __unvisited_nnz_delta_27922_local_28008, _unvisited_stored_27047, _unvisited_stored_27048, _unvisited_size_27049, _unvisited_size_27050, _unvisited_to_sparse_27051, _unvisited_size_27052, _unvisited_size_27053, __unvisited_alt_27036_stored_27054, __unvisited_alt_27036_stored_27055, _unvisited_est_27056, __unvisited_nnz_count_27040_local_28432, _unvisited_stored_27057, _unvisited_stored_27058, _unvisited_size_27059, _unvisited_size_27060, _unvisited_to_sparse_27061, _frontier_stored_27008, _unvisited_stored_27009, _frontier_stored_27010, _G_size_27011, _unvisited_stored_27013, __G_T_27007_size_27014, _frontier_size_27016, _push_pull_cost_27017, _push_pull_cost_27018, _push_pull_condition_27019, ___frontier_26996_alt_27084_size_27090, ___frontier_26996_alt_27084_size_27091, __frontier_alt_27020_size_27092, _unvisited_stored_27093, __frontier_alt_27020_size_27094, _G_size_27095, _unvisited_stored_27097, __frontier_26996_est_27098, __frontier_26996_use_dense_27089, ____frontier_26996_alt_27084_nnz_count_27088_local_28968, ___frontier_26996_alt_27084_stored_27099, ___frontier_26996_alt_27084_stored_27100, ___frontier_26996_alt_27084_size_27101, ___frontier_26996_alt_27084_size_27102, __frontier_26996_to_sparse_27103, ___frontier_26996_alt_27084_size_27105, ___frontier_26996_alt_27084_size_27106, __frontier_alt_27020_size_27107, _unvisited_stored_27108, __G_T_27007_size_27109, _unvisited_stored_27110, __frontier_alt_27020_size_27111, __frontier_26996_est_27113, __frontier_26996_use_dense_27104, _short_circuit_29409, ____frontier_26996_alt_27084_nnz_count_27088_local_29496, ___frontier_26996_alt_27084_stored_27114, ___frontier_26996_alt_27084_stored_27115, ___frontier_26996_alt_27084_size_27116, ___frontier_26996_alt_27084_size_27117, __frontier_26996_to_sparse_27118, _short_circuit_29499, ___frontier_26996_alt_27084_size_27120, ___frontier_26996_alt_27084_size_27121, __frontier_alt_27020_size_27122, __unvisited_alt_27036_size_27123, __frontier_alt_27020_size_27124, _G_size_27125, __unvisited_alt_27036_stored_27127, __frontier_26996_est_27128, __frontier_26996_use_dense_27119, ____frontier_26996_alt_27084_nnz_count_27088_local_30125, ___frontier_26996_alt_27084_stored_27129, ___frontier_26996_alt_27084_stored_27130, ___frontier_26996_alt_27084_size_27131, ___frontier_26996_alt_27084_size_27132, __frontier_26996_to_sparse_27133, ___frontier_26996_alt_27084_size_27135, ___frontier_26996_alt_27084_size_27136, __frontier_alt_27020_size_27137, __unvisited_alt_27036_size_27138, __G_T_27007_size_27139, __unvisited_alt_27036_stored_27140, __frontier_alt_27020_size_27141, __frontier_26996_est_27143, __frontier_26996_use_dense_27134, _short_circuit_30566, ____frontier_26996_alt_27084_nnz_count_27088_local_30653, ___frontier_26996_alt_27084_stored_27144, ___frontier_26996_alt_27084_stored_27145, ___frontier_26996_alt_27084_size_27146, ___frontier_26996_alt_27084_size_27147, __frontier_26996_to_sparse_27148, _short_circuit_30656, __init_arg_27003_local_27749, _unvisited_size_27063, _unvisited_size_27064, _unvisited_stored_27065, _unvisited_stored_27066, _unvisited_est_27067, _unvisited_use_dense_27062, _unvisited_nnz_delta_31170, __unvisited_nnz_delta_31170_local_31256, _unvisited_stored_27068, _unvisited_stored_27069, _unvisited_size_27070, _unvisited_size_27071, _unvisited_to_sparse_27072, _unvisited_size_27073, _unvisited_size_27074, __unvisited_alt_27036_stored_27075, __unvisited_alt_27036_stored_27076, _unvisited_est_27077, __unvisited_nnz_count_27040_local_31680, _unvisited_stored_27078, _unvisited_stored_27079, _unvisited_size_27080, _unvisited_size_27081, _unvisited_to_sparse_27082, ___frontier_26996_alt_27084_size_27150, ___frontier_26996_alt_27084_size_27151, _frontier_stored_27152, _unvisited_stored_27153, _frontier_stored_27154, _G_size_27155, _unvisited_stored_27157, __frontier_26996_est_27158, __frontier_26996_use_dense_27149, ____frontier_26996_alt_27084_nnz_count_27088_local_32216, ___frontier_26996_alt_27084_stored_27159, ___frontier_26996_alt_27084_stored_27160, ___frontier_26996_alt_27084_size_27161, ___frontier_26996_alt_27084_size_27162, __frontier_26996_to_sparse_27163, ___frontier_26996_alt_27084_size_27165, ___frontier_26996_alt_27084_size_27166, _frontier_stored_27167, _unvisited_stored_27168, __G_T_27007_size_27169, _unvisited_stored_27170, _frontier_stored_27171, _frontier_size_27173, __frontier_26996_est_27174, __frontier_26996_use_dense_27164, _short_circuit_32659, ____frontier_26996_alt_27084_nnz_count_27088_local_32746, ___frontier_26996_alt_27084_stored_27175, ___frontier_26996_alt_27084_stored_27176, ___frontier_26996_alt_27084_size_27177, ___frontier_26996_alt_27084_size_27178, __frontier_26996_to_sparse_27179, _short_circuit_32749, ___frontier_26996_alt_27084_size_27181, ___frontier_26996_alt_27084_size_27182, _frontier_stored_27183, __unvisited_alt_27036_size_27184, _frontier_stored_27185, _G_size_27186, __unvisited_alt_27036_stored_27188, __frontier_26996_est_27189, __frontier_26996_use_dense_27180, ____frontier_26996_alt_27084_nnz_count_27088_local_33375, ___frontier_26996_alt_27084_stored_27190, ___frontier_26996_alt_27084_stored_27191, ___frontier_26996_alt_27084_size_27192, ___frontier_26996_alt_27084_size_27193, __frontier_26996_to_sparse_27194, ___frontier_26996_alt_27084_size_27196, ___frontier_26996_alt_27084_size_27197, _frontier_stored_27198, __unvisited_alt_27036_size_27199, __G_T_27007_size_27200, __unvisited_alt_27036_stored_27201, _frontier_stored_27202, _frontier_size_27204, __frontier_26996_est_27205, __frontier_26996_use_dense_27195, _short_circuit_33818, ____frontier_26996_alt_27084_nnz_count_27088_local_33905, ___frontier_26996_alt_27084_stored_27206, ___frontier_26996_alt_27084_stored_27207, ___frontier_26996_alt_27084_size_27208, ___frontier_26996_alt_27084_size_27209, __frontier_26996_to_sparse_27210, _short_circuit_33908, __frontier_alt_27020_size_27026, __frontier_alt_27020_size_27027, __frontier_26996_stored_27028, __frontier_26996_stored_27029, _frontier_est_27030, _frontier_use_dense_27025, ___frontier_alt_27020_nnz_count_27024_local_34515, __frontier_alt_27020_stored_27031, __frontier_alt_27020_stored_27032, __frontier_alt_27020_size_27033, __frontier_alt_27020_size_27034, _frontier_to_sparse_27035, ___frontier_alt_27020_nnz_count_27024_local_34959, _nonempty_local_35312, _nonempty_local_35402, _unvisited_in_alt_27083, _condition_27004, _init_arg_27212, _init_arg_27213, _W_alt_27211, __W_alt_27211_nnz_count_27215, _W_in_dense_27214, _init_arg_27228, _init_arg_27229, _upd_alt_27227, __upd_alt_27227_nnz_count_27231, _upd_in_dense_27230, _H_size_26991, _H_size_26992, _H_slice_26990, _init_arg_27005, __init_arg_27005_local_35602, __W_alt_27211_size_27217, __W_alt_27211_size_27218, __H_slice_26990_stored_27219, __H_slice_26990_stored_27220, _W_est_27221, _W_use_dense_27216, ___W_alt_27211_nnz_count_27215_local_35711, __W_alt_27211_stored_27222, __W_alt_27211_stored_27223, __W_alt_27211_size_27224, __W_alt_27211_size_27225, _W_to_sparse_27226, _H_slice_26993, _init_arg_27006, __init_arg_27006_local_35955, __upd_alt_27227_size_27233, __upd_alt_27227_size_27234, __H_slice_26993_stored_27235, __H_slice_26993_stored_27236, _upd_est_27237, _upd_use_dense_27232, ___upd_alt_27227_nnz_count_27231_local_36063, __upd_alt_27227_stored_27238, __upd_alt_27227_stored_27239, __upd_alt_27227_size_27240, __upd_alt_27227_size_27241, _upd_to_sparse_27242, __upd_alt_27227_size_27244, __upd_alt_27227_size_27245, __H_slice_26993_stored_27246, __H_slice_26993_stored_27247, _upd_est_27248, _upd_use_dense_27243, ___upd_alt_27227_nnz_count_27231_local_36356, __upd_alt_27227_stored_27249, __upd_alt_27227_stored_27250, __upd_alt_27227_size_27251, __upd_alt_27227_size_27252, _upd_to_sparse_27253, _d_27001, centrality, _centrality_26999, _nS0_local_36690
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_27040 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_27040 = glam_release!(_unvisited_nnz_count_27040, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_27040 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_27040_local_27303 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_27040, ) = kernel_03ea1893c062401689232391d2f61aaf(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_27040, __unvisited_nnz_count_27040_local_27303, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_27040_local_27303 = glam_release!(__unvisited_nnz_count_27040_local_27303, glam_args)
    _init_arg_26997 = glam_size(frontier, 0)
    _init_arg_26998 = glam_size(frontier, 1)
    _frontier_26996 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_26997[]) * Int(_init_arg_26998[]))), Int(_init_arg_26998[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26997[]) + 1)), zeros(Bool, Int(_init_arg_26997[]) * Int(_init_arg_26998[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26997[])))
    _init_arg_26997 = glam_release!(_init_arg_26997, glam_args)
    _init_arg_26998 = glam_release!(_init_arg_26998, glam_args)
    _G_T_27007 = glam_transpose(G, (1, 0,))
    _G_stored_27012 = glam_dimension_size(G, 1)
    __G_T_27007_stored_27015 = glam_dimension_size(_G_T_27007, 1)
    _init_arg_27021 = glam_size(frontier, 0)
    _init_arg_27022 = glam_size(frontier, 1)
    _frontier_alt_27020 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27021[]) * Int(_init_arg_27022[]))), Int(_init_arg_27022[])), Int(_init_arg_27021[])))
    _init_arg_27021 = glam_release!(_init_arg_27021, glam_args)
    _init_arg_27022 = glam_release!(_init_arg_27022, glam_args)
    __frontier_alt_27020_nnz_count_27024 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_27023 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_27007_stored_27015, _G_T_27007, _G_stored_27012, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_168afbd84e484e02a54f37300bfa0c57(__G_T_27007_stored_27015, _G_T_27007, _G_stored_27012, _frontier_26996, _frontier_alt_27020, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_27023)
    _init_arg_27037 = glam_size(unvisited, 0)
    _init_arg_27038 = glam_size(unvisited, 1)
    _unvisited_alt_27036 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_27037[]) * Int(_init_arg_27038[]))), Int(_init_arg_27038[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_27037[]) + 1)), zeros(Bool, Int(_init_arg_27037[]) * Int(_init_arg_27038[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_27037[])))
    _init_arg_27037 = glam_release!(_init_arg_27037, glam_args)
    _init_arg_27038 = glam_release!(_init_arg_27038, glam_args)
    _unvisited_in_dense_27039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_27007_stored_27015, _G_T_27007, _G_stored_27012, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_1971fdf736494b5da9c7b64416a34b80(__G_T_27007_stored_27015, _G_T_27007, _G_stored_27012, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_27039)
    _init_arg_27085 = glam_size(_frontier_26996, 0)
    _init_arg_27086 = glam_size(_frontier_26996, 1)
    __frontier_26996_alt_27084 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27085[]) * Int(_init_arg_27086[]))), Int(_init_arg_27086[])), Int(_init_arg_27085[])))
    _init_arg_27085 = glam_release!(_init_arg_27085, glam_args)
    _init_arg_27086 = glam_release!(_init_arg_27086, glam_args)
    ___frontier_26996_alt_27084_nnz_count_27088 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_27007_stored_27015, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_028f50aee58d4c24a459af06f9be2ef5(__G_T_27007_stored_27015, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_26996_in_dense_27087)
    _G_stored_27096 = glam_dimension_size(G, 1)
    __G_T_27007_stored_27112 = glam_dimension_size(_G_T_27007, 1)
    _G_stored_27126 = glam_dimension_size(G, 1)
    __G_T_27007_stored_27142 = glam_dimension_size(_G_T_27007, 1)
    _G_stored_27156 = glam_dimension_size(G, 1)
    __G_T_27007_stored_27172 = glam_dimension_size(_G_T_27007, 1)
    _G_stored_27187 = glam_dimension_size(G, 1)
    __G_T_27007_stored_27203 = glam_dimension_size(_G_T_27007, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a350a7d8dc464268b4423b54bfd07b16(d, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_26996_in_dense_27087 = glam_release!(__frontier_26996_in_dense_27087, glam_args)
        if _frontier_in_dense_27023[]
            _frontier_in_dense_27023 = glam_release!(_frontier_in_dense_27023, glam_args)
            _init_arg_27003 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_27003_local_27661 = Finch.Scalar{0, Int64}(0)
            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1c4d216f137e42b996837222d86aec05(paths, _frontier_alt_27020, d, H, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_alt_27036, _unvisited_in_dense_27039, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_27003, __init_arg_27003_local_27661, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_27003_local_27661 = glam_release!(__init_arg_27003_local_27661, glam_args)
            _init_arg_27003 = glam_release!(_init_arg_27003, glam_args)
            if _unvisited_in_dense_27039[]
                _unvisited_in_dense_27039 = glam_release!(_unvisited_in_dense_27039, glam_args)
                _unvisited_size_27042 = glam_size(unvisited, 0)
                _unvisited_size_27043 = glam_size(unvisited, 1)
                _unvisited_stored_27044 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                _unvisited_stored_27045 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                _unvisited_est_27046 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_27041 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_de4bb62227a340c9a3e51eaa7f2acc54(_unvisited_stored_27044, _unvisited_stored_27045, _unvisited_size_27042, _unvisited_size_27043, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_27046, _unvisited_use_dense_27041)
                _unvisited_est_27046 = glam_release!(_unvisited_est_27046, glam_args)
                _unvisited_size_27042 = glam_release!(_unvisited_size_27042, glam_args)
                _unvisited_size_27043 = glam_release!(_unvisited_size_27043, glam_args)
                _unvisited_stored_27044 = glam_release!(_unvisited_stored_27044, glam_args)
                _unvisited_stored_27045 = glam_release!(_unvisited_stored_27045, glam_args)
                if _unvisited_use_dense_27041[]
                    _unvisited_nnz_delta_27922 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_27922_local_28008 = Finch.Scalar{0, Int64}(0)
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_27040, ) = kernel_965f5eb992204213b11d51f80270375d(unvisited, _frontier_alt_27020, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_27040, _unvisited_nnz_delta_27922, __unvisited_nnz_delta_27922_local_28008, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_27922_local_28008 = glam_release!(__unvisited_nnz_delta_27922_local_28008, glam_args)
                    _unvisited_nnz_delta_27922 = glam_release!(_unvisited_nnz_delta_27922, glam_args)
                    _unvisited_use_dense_27041 = glam_release!(_unvisited_use_dense_27041, glam_args)
                    _unvisited_stored_27047 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                    _unvisited_stored_27048 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                    _unvisited_size_27049 = glam_size(unvisited, 0)
                    _unvisited_size_27050 = glam_size(unvisited, 1)
                    _unvisited_use_dense_27041 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_27051 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_to_sparse_27051, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d33413fd5db54303a44fc1cc53bc667b(_unvisited_stored_27047, _unvisited_stored_27048, _unvisited_size_27049, _unvisited_size_27050, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_27041, _unvisited_to_sparse_27051)
                    _unvisited_size_27049 = glam_release!(_unvisited_size_27049, glam_args)
                    _unvisited_size_27050 = glam_release!(_unvisited_size_27050, glam_args)
                    _unvisited_stored_27047 = glam_release!(_unvisited_stored_27047, glam_args)
                    _unvisited_stored_27048 = glam_release!(_unvisited_stored_27048, glam_args)
                    if _unvisited_to_sparse_27051[]
                        _unvisited_to_sparse_27051 = glam_release!(_unvisited_to_sparse_27051, glam_args)
                        _unvisited_alt_27036 = glam_release!(_unvisited_alt_27036, glam_args)
                        _unvisited_alt_27036 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ace4347bbd684e33bb891e76009e4ead(unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27036, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_27051 = glam_release!(_unvisited_to_sparse_27051, glam_args)
                    end
                else
                    _unvisited_alt_27036 = glam_release!(_unvisited_alt_27036, glam_args)
                    _unvisited_alt_27036 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_bcce842fdb684018ae10e3af56ecbc89(unvisited, _frontier_alt_27020, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27036, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_27039 = glam_release!(_unvisited_in_dense_27039, glam_args)
                _unvisited_size_27052 = glam_size(unvisited, 0)
                _unvisited_size_27053 = glam_size(unvisited, 1)
                __unvisited_alt_27036_stored_27054 = glam_dimension_size(_unvisited_alt_27036, 0)
                __unvisited_alt_27036_stored_27055 = glam_dimension_size(_unvisited_alt_27036, 1)
                _unvisited_est_27056 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_27041 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_de4bb62227a340c9a3e51eaa7f2acc54(__unvisited_alt_27036_stored_27054, __unvisited_alt_27036_stored_27055, _unvisited_size_27052, _unvisited_size_27053, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_27056, _unvisited_use_dense_27041)
                __unvisited_alt_27036_stored_27054 = glam_release!(__unvisited_alt_27036_stored_27054, glam_args)
                __unvisited_alt_27036_stored_27055 = glam_release!(__unvisited_alt_27036_stored_27055, glam_args)
                _unvisited_est_27056 = glam_release!(_unvisited_est_27056, glam_args)
                _unvisited_size_27052 = glam_release!(_unvisited_size_27052, glam_args)
                _unvisited_size_27053 = glam_release!(_unvisited_size_27053, glam_args)
                if _unvisited_use_dense_27041[]
                    _unvisited_nnz_count_27040 = glam_release!(_unvisited_nnz_count_27040, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_27036, 0), finch_size(_unvisited_alt_27036, 1), ))
                    _unvisited_nnz_count_27040 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_27040_local_28432 = Finch.Scalar{0, Int64}(0)
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_27040, ) = kernel_1765df3de9674432a5534ad345736478(_unvisited_alt_27036, _frontier_alt_27020, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_27040, __unvisited_nnz_count_27040_local_28432, finch_size(_unvisited_alt_27036, 0), finch_size(_unvisited_alt_27036, 1))
                    __unvisited_nnz_count_27040_local_28432 = glam_release!(__unvisited_nnz_count_27040_local_28432, glam_args)
                    _unvisited_use_dense_27041 = glam_release!(_unvisited_use_dense_27041, glam_args)
                    _unvisited_stored_27057 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                    _unvisited_stored_27058 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                    _unvisited_size_27059 = glam_size(unvisited, 0)
                    _unvisited_size_27060 = glam_size(unvisited, 1)
                    _unvisited_use_dense_27041 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_27061 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_to_sparse_27061, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d33413fd5db54303a44fc1cc53bc667b(_unvisited_stored_27057, _unvisited_stored_27058, _unvisited_size_27059, _unvisited_size_27060, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_27041, _unvisited_to_sparse_27061)
                    _unvisited_size_27059 = glam_release!(_unvisited_size_27059, glam_args)
                    _unvisited_size_27060 = glam_release!(_unvisited_size_27060, glam_args)
                    _unvisited_stored_27057 = glam_release!(_unvisited_stored_27057, glam_args)
                    _unvisited_stored_27058 = glam_release!(_unvisited_stored_27058, glam_args)
                    if _unvisited_to_sparse_27061[]
                        _unvisited_to_sparse_27061 = glam_release!(_unvisited_to_sparse_27061, glam_args)
                        _unvisited_alt_27036 = glam_release!(_unvisited_alt_27036, glam_args)
                        _unvisited_alt_27036 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ace4347bbd684e33bb891e76009e4ead(unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27036, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_27061 = glam_release!(_unvisited_to_sparse_27061, glam_args)
                    end
                else
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_13e8e6594d9c4f1199bca5d193891c4b(_unvisited_alt_27036, _frontier_alt_27020, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_27036, 0), finch_size(_unvisited_alt_27036, 1))
                end
            end
            _unvisited_in_dense_27039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, _unvisited_use_dense_27041, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_71f02f31870f449b8a35d95daf545d24(_unvisited_use_dense_27041, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_27039)
            _frontier_stored_27008 = glam_nnz(_frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, 0)
            if _unvisited_use_dense_27041[]
                _unvisited_use_dense_27041 = glam_release!(_unvisited_use_dense_27041, glam_args)
                _unvisited_stored_27009 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                _frontier_stored_27010 = glam_nnz(_frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, 1)
                _G_size_27011 = glam_size(G, 0)
                _unvisited_stored_27013 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                __G_T_27007_size_27014 = glam_size(_G_T_27007, 0)
                _frontier_size_27016 = glam_size(_frontier_alt_27020, 1)
                _push_pull_cost_27017 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_27018 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_27019 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _push_pull_condition_27019, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ed7ec6557e940c8b3d03f3b494e257a(_frontier_stored_27008, _unvisited_stored_27009, _frontier_stored_27010, _G_size_27011, _G_stored_27012, _unvisited_stored_27013, __G_T_27007_size_27014, __G_T_27007_stored_27015, _frontier_size_27016, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_27017, _push_pull_cost_27018, _push_pull_condition_27019)
                __G_T_27007_size_27014 = glam_release!(__G_T_27007_size_27014, glam_args)
                _G_size_27011 = glam_release!(_G_size_27011, glam_args)
                _frontier_size_27016 = glam_release!(_frontier_size_27016, glam_args)
                _frontier_stored_27008 = glam_release!(_frontier_stored_27008, glam_args)
                _frontier_stored_27010 = glam_release!(_frontier_stored_27010, glam_args)
                _push_pull_cost_27017 = glam_release!(_push_pull_cost_27017, glam_args)
                _push_pull_cost_27018 = glam_release!(_push_pull_cost_27018, glam_args)
                _unvisited_stored_27009 = glam_release!(_unvisited_stored_27009, glam_args)
                _unvisited_stored_27013 = glam_release!(_unvisited_stored_27013, glam_args)
                if _push_pull_condition_27019[]
                    _push_pull_condition_27019 = glam_release!(_push_pull_condition_27019, glam_args)
                    ___frontier_26996_alt_27084_size_27090 = glam_size(__frontier_26996_alt_27084, 0)
                    ___frontier_26996_alt_27084_size_27091 = glam_size(__frontier_26996_alt_27084, 1)
                    __frontier_alt_27020_size_27092 = glam_size(_frontier_alt_27020, 0)
                    _unvisited_stored_27093 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                    __frontier_alt_27020_size_27094 = glam_size(_frontier_alt_27020, 1)
                    _G_size_27095 = glam_size(G, 0)
                    _unvisited_stored_27097 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                    __frontier_26996_est_27098 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26996_use_dense_27089 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27089, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_10622db516c4453ebbdaea0be50df446(__frontier_alt_27020_size_27092, _unvisited_stored_27093, __frontier_alt_27020_size_27094, _G_size_27095, _G_stored_27096, _unvisited_stored_27097, ___frontier_26996_alt_27084_size_27090, ___frontier_26996_alt_27084_size_27091, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_est_27098, __frontier_26996_use_dense_27089)
                    ___frontier_26996_alt_27084_size_27090 = glam_release!(___frontier_26996_alt_27084_size_27090, glam_args)
                    ___frontier_26996_alt_27084_size_27091 = glam_release!(___frontier_26996_alt_27084_size_27091, glam_args)
                    __frontier_26996_est_27098 = glam_release!(__frontier_26996_est_27098, glam_args)
                    __frontier_alt_27020_size_27092 = glam_release!(__frontier_alt_27020_size_27092, glam_args)
                    __frontier_alt_27020_size_27094 = glam_release!(__frontier_alt_27020_size_27094, glam_args)
                    _G_size_27095 = glam_release!(_G_size_27095, glam_args)
                    _unvisited_stored_27093 = glam_release!(_unvisited_stored_27093, glam_args)
                    _unvisited_stored_27097 = glam_release!(_unvisited_stored_27097, glam_args)
                    if __frontier_26996_use_dense_27089[]
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
                        __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
                        __frontier_26996_alt_27084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_27020, 0), finch_size(G, 1), ))
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_26996_alt_27084_nnz_count_27088_local_28968 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26996_alt_27084_nnz_count_27088, ) = kernel_9ee494894c234138ae52165ade4d968b(_frontier_alt_27020, G, unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_alt_27036, _unvisited_in_dense_27039, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, ____frontier_26996_alt_27084_nnz_count_27088_local_28968, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), finch_size(G, 1))
                        ____frontier_26996_alt_27084_nnz_count_27088_local_28968 = glam_release!(____frontier_26996_alt_27084_nnz_count_27088_local_28968, glam_args)
                        __frontier_26996_use_dense_27089 = glam_release!(__frontier_26996_use_dense_27089, glam_args)
                        ___frontier_26996_alt_27084_stored_27099 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
                        ___frontier_26996_alt_27084_stored_27100 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
                        ___frontier_26996_alt_27084_size_27101 = glam_size(__frontier_26996_alt_27084, 0)
                        ___frontier_26996_alt_27084_size_27102 = glam_size(__frontier_26996_alt_27084, 1)
                        __frontier_26996_use_dense_27089 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26996_to_sparse_27103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_to_sparse_27103, __frontier_26996_use_dense_27089, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52d7dfe0806b4056aa7ed66cde449258(___frontier_26996_alt_27084_stored_27099, ___frontier_26996_alt_27084_stored_27100, ___frontier_26996_alt_27084_size_27101, ___frontier_26996_alt_27084_size_27102, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_use_dense_27089, __frontier_26996_to_sparse_27103)
                        ___frontier_26996_alt_27084_size_27101 = glam_release!(___frontier_26996_alt_27084_size_27101, glam_args)
                        ___frontier_26996_alt_27084_size_27102 = glam_release!(___frontier_26996_alt_27084_size_27102, glam_args)
                        ___frontier_26996_alt_27084_stored_27099 = glam_release!(___frontier_26996_alt_27084_stored_27099, glam_args)
                        ___frontier_26996_alt_27084_stored_27100 = glam_release!(___frontier_26996_alt_27084_stored_27100, glam_args)
                        if __frontier_26996_to_sparse_27103[]
                            __frontier_26996_to_sparse_27103 = glam_release!(__frontier_26996_to_sparse_27103, glam_args)
                            _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                            _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27089, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6ea541d3d8f42a797c83f84ac663d3f(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_use_dense_27089, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                        else
                            __frontier_26996_to_sparse_27103 = glam_release!(__frontier_26996_to_sparse_27103, glam_args)
                        end
                    else
                        _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                        _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27020, 0), finch_size(G, 1), ))
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27089, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_059b87a601f84641bdd37ff7dd1ffc45(_frontier_alt_27020, G, unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27089, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _unvisited_alt_27036, _unvisited_in_dense_27039, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_26996, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), finch_size(G, 1))
                    end
                    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c1a1712383234cbaab1d7ec00398570b(__frontier_26996_use_dense_27089, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_in_dense_27087)
                    __frontier_26996_use_dense_27089 = glam_release!(__frontier_26996_use_dense_27089, glam_args)
                else
                    _push_pull_condition_27019 = glam_release!(_push_pull_condition_27019, glam_args)
                    ___frontier_26996_alt_27084_size_27105 = glam_size(__frontier_26996_alt_27084, 0)
                    ___frontier_26996_alt_27084_size_27106 = glam_size(__frontier_26996_alt_27084, 1)
                    __frontier_alt_27020_size_27107 = glam_size(_frontier_alt_27020, 0)
                    _unvisited_stored_27108 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                    __G_T_27007_size_27109 = glam_size(_G_T_27007, 0)
                    _unvisited_stored_27110 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                    __frontier_alt_27020_size_27111 = glam_size(_frontier_alt_27020, 1)
                    __frontier_26996_est_27113 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26996_use_dense_27104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27104, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f2896d9bd57b4ffc81547a47f4d5f4f5(__frontier_alt_27020_size_27107, _unvisited_stored_27108, __G_T_27007_size_27109, _unvisited_stored_27110, __frontier_alt_27020_size_27111, __G_T_27007_stored_27112, ___frontier_26996_alt_27084_size_27105, ___frontier_26996_alt_27084_size_27106, __G_T_27007_stored_27015, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_est_27113, __frontier_26996_use_dense_27104)
                    ___frontier_26996_alt_27084_size_27105 = glam_release!(___frontier_26996_alt_27084_size_27105, glam_args)
                    ___frontier_26996_alt_27084_size_27106 = glam_release!(___frontier_26996_alt_27084_size_27106, glam_args)
                    __G_T_27007_size_27109 = glam_release!(__G_T_27007_size_27109, glam_args)
                    __frontier_26996_est_27113 = glam_release!(__frontier_26996_est_27113, glam_args)
                    __frontier_alt_27020_size_27107 = glam_release!(__frontier_alt_27020_size_27107, glam_args)
                    __frontier_alt_27020_size_27111 = glam_release!(__frontier_alt_27020_size_27111, glam_args)
                    _unvisited_stored_27108 = glam_release!(_unvisited_stored_27108, glam_args)
                    _unvisited_stored_27110 = glam_release!(_unvisited_stored_27110, glam_args)
                    if __frontier_26996_use_dense_27104[]
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
                        __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
                        __frontier_26996_alt_27084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_27020, 0), finch_size(_G_T_27007, 0), ))
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_29409 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_26996_alt_27084_nnz_count_27088_local_29496 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26996_alt_27084_nnz_count_27088, ) = kernel_c971c6ca571b4e7b9cb30879d44c3a67(_frontier_alt_27020, _G_T_27007, unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, _short_circuit_29409, ____frontier_26996_alt_27084_nnz_count_27088_local_29496, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), finch_size(_G_T_27007, 0))
                        ____frontier_26996_alt_27084_nnz_count_27088_local_29496 = glam_release!(____frontier_26996_alt_27084_nnz_count_27088_local_29496, glam_args)
                        __frontier_26996_use_dense_27104 = glam_release!(__frontier_26996_use_dense_27104, glam_args)
                        _short_circuit_29409 = glam_release!(_short_circuit_29409, glam_args)
                        ___frontier_26996_alt_27084_stored_27114 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
                        ___frontier_26996_alt_27084_stored_27115 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
                        ___frontier_26996_alt_27084_size_27116 = glam_size(__frontier_26996_alt_27084, 0)
                        ___frontier_26996_alt_27084_size_27117 = glam_size(__frontier_26996_alt_27084, 1)
                        __frontier_26996_use_dense_27104 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26996_to_sparse_27118 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_to_sparse_27118, __frontier_26996_use_dense_27104, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52d7dfe0806b4056aa7ed66cde449258(___frontier_26996_alt_27084_stored_27114, ___frontier_26996_alt_27084_stored_27115, ___frontier_26996_alt_27084_size_27116, ___frontier_26996_alt_27084_size_27117, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_use_dense_27104, __frontier_26996_to_sparse_27118)
                        ___frontier_26996_alt_27084_size_27116 = glam_release!(___frontier_26996_alt_27084_size_27116, glam_args)
                        ___frontier_26996_alt_27084_size_27117 = glam_release!(___frontier_26996_alt_27084_size_27117, glam_args)
                        ___frontier_26996_alt_27084_stored_27114 = glam_release!(___frontier_26996_alt_27084_stored_27114, glam_args)
                        ___frontier_26996_alt_27084_stored_27115 = glam_release!(___frontier_26996_alt_27084_stored_27115, glam_args)
                        if __frontier_26996_to_sparse_27118[]
                            __frontier_26996_to_sparse_27118 = glam_release!(__frontier_26996_to_sparse_27118, glam_args)
                            _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                            _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27104, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6ea541d3d8f42a797c83f84ac663d3f(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_use_dense_27104, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                        else
                            __frontier_26996_to_sparse_27118 = glam_release!(__frontier_26996_to_sparse_27118, glam_args)
                        end
                    else
                        _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                        _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27020, 0), finch_size(_G_T_27007, 0), ))
                        _short_circuit_29499 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27104, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3e8b7f6d00d8425e8fb301942f1dfb0a(_frontier_alt_27020, _G_T_27007, unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27104, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_26996, _short_circuit_29499, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), finch_size(_G_T_27007, 0))
                        _short_circuit_29499 = glam_release!(_short_circuit_29499, glam_args)
                    end
                    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c1a1712383234cbaab1d7ec00398570b(__frontier_26996_use_dense_27104, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_in_dense_27087)
                    __frontier_26996_use_dense_27104 = glam_release!(__frontier_26996_use_dense_27104, glam_args)
                end
            else
                _unvisited_use_dense_27041 = glam_release!(_unvisited_use_dense_27041, glam_args)
                _unvisited_stored_27009 = glam_dimension_size(_unvisited_alt_27036, 0)
                _frontier_stored_27010 = glam_nnz(_frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, 1)
                _G_size_27011 = glam_size(G, 0)
                _unvisited_stored_27013 = glam_dimension_size(_unvisited_alt_27036, 1)
                __G_T_27007_size_27014 = glam_size(_G_T_27007, 0)
                _frontier_size_27016 = glam_size(_frontier_alt_27020, 1)
                _push_pull_cost_27017 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_27018 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_27019 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _push_pull_condition_27019, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ed7ec6557e940c8b3d03f3b494e257a(_frontier_stored_27008, _unvisited_stored_27009, _frontier_stored_27010, _G_size_27011, _G_stored_27012, _unvisited_stored_27013, __G_T_27007_size_27014, __G_T_27007_stored_27015, _frontier_size_27016, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_27017, _push_pull_cost_27018, _push_pull_condition_27019)
                __G_T_27007_size_27014 = glam_release!(__G_T_27007_size_27014, glam_args)
                _G_size_27011 = glam_release!(_G_size_27011, glam_args)
                _frontier_size_27016 = glam_release!(_frontier_size_27016, glam_args)
                _frontier_stored_27008 = glam_release!(_frontier_stored_27008, glam_args)
                _frontier_stored_27010 = glam_release!(_frontier_stored_27010, glam_args)
                _push_pull_cost_27017 = glam_release!(_push_pull_cost_27017, glam_args)
                _push_pull_cost_27018 = glam_release!(_push_pull_cost_27018, glam_args)
                _unvisited_stored_27009 = glam_release!(_unvisited_stored_27009, glam_args)
                _unvisited_stored_27013 = glam_release!(_unvisited_stored_27013, glam_args)
                if _push_pull_condition_27019[]
                    _push_pull_condition_27019 = glam_release!(_push_pull_condition_27019, glam_args)
                    ___frontier_26996_alt_27084_size_27120 = glam_size(__frontier_26996_alt_27084, 0)
                    ___frontier_26996_alt_27084_size_27121 = glam_size(__frontier_26996_alt_27084, 1)
                    __frontier_alt_27020_size_27122 = glam_size(_frontier_alt_27020, 0)
                    __unvisited_alt_27036_size_27123 = glam_size(_unvisited_alt_27036, 0)
                    __frontier_alt_27020_size_27124 = glam_size(_frontier_alt_27020, 1)
                    _G_size_27125 = glam_size(G, 0)
                    __unvisited_alt_27036_stored_27127 = glam_dimension_size(_unvisited_alt_27036, 1)
                    __frontier_26996_est_27128 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26996_use_dense_27119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27119, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_27ab9407e35f4ebd8833e5acb65b5d24(__frontier_alt_27020_size_27122, __unvisited_alt_27036_size_27123, __frontier_alt_27020_size_27124, _G_size_27125, _G_stored_27126, __unvisited_alt_27036_stored_27127, ___frontier_26996_alt_27084_size_27120, ___frontier_26996_alt_27084_size_27121, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_est_27128, __frontier_26996_use_dense_27119)
                    ___frontier_26996_alt_27084_size_27120 = glam_release!(___frontier_26996_alt_27084_size_27120, glam_args)
                    ___frontier_26996_alt_27084_size_27121 = glam_release!(___frontier_26996_alt_27084_size_27121, glam_args)
                    __frontier_26996_est_27128 = glam_release!(__frontier_26996_est_27128, glam_args)
                    __frontier_alt_27020_size_27122 = glam_release!(__frontier_alt_27020_size_27122, glam_args)
                    __frontier_alt_27020_size_27124 = glam_release!(__frontier_alt_27020_size_27124, glam_args)
                    __unvisited_alt_27036_size_27123 = glam_release!(__unvisited_alt_27036_size_27123, glam_args)
                    __unvisited_alt_27036_stored_27127 = glam_release!(__unvisited_alt_27036_stored_27127, glam_args)
                    _G_size_27125 = glam_release!(_G_size_27125, glam_args)
                    if __frontier_26996_use_dense_27119[]
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
                        __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
                        __frontier_26996_alt_27084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_27020, 0), finch_size(G, 1), ))
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_26996_alt_27084_nnz_count_27088_local_30125 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26996_alt_27084_nnz_count_27088, ) = kernel_c8c52d8794ed4a328a1b855b081147b6(_frontier_alt_27020, G, _unvisited_alt_27036, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_in_dense_27039, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, ____frontier_26996_alt_27084_nnz_count_27088_local_30125, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), finch_size(G, 1))
                        ____frontier_26996_alt_27084_nnz_count_27088_local_30125 = glam_release!(____frontier_26996_alt_27084_nnz_count_27088_local_30125, glam_args)
                        __frontier_26996_use_dense_27119 = glam_release!(__frontier_26996_use_dense_27119, glam_args)
                        ___frontier_26996_alt_27084_stored_27129 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
                        ___frontier_26996_alt_27084_stored_27130 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
                        ___frontier_26996_alt_27084_size_27131 = glam_size(__frontier_26996_alt_27084, 0)
                        ___frontier_26996_alt_27084_size_27132 = glam_size(__frontier_26996_alt_27084, 1)
                        __frontier_26996_use_dense_27119 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26996_to_sparse_27133 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_to_sparse_27133, __frontier_26996_use_dense_27119, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52d7dfe0806b4056aa7ed66cde449258(___frontier_26996_alt_27084_stored_27129, ___frontier_26996_alt_27084_stored_27130, ___frontier_26996_alt_27084_size_27131, ___frontier_26996_alt_27084_size_27132, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_use_dense_27119, __frontier_26996_to_sparse_27133)
                        ___frontier_26996_alt_27084_size_27131 = glam_release!(___frontier_26996_alt_27084_size_27131, glam_args)
                        ___frontier_26996_alt_27084_size_27132 = glam_release!(___frontier_26996_alt_27084_size_27132, glam_args)
                        ___frontier_26996_alt_27084_stored_27129 = glam_release!(___frontier_26996_alt_27084_stored_27129, glam_args)
                        ___frontier_26996_alt_27084_stored_27130 = glam_release!(___frontier_26996_alt_27084_stored_27130, glam_args)
                        if __frontier_26996_to_sparse_27133[]
                            __frontier_26996_to_sparse_27133 = glam_release!(__frontier_26996_to_sparse_27133, glam_args)
                            _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                            _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27119, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6ea541d3d8f42a797c83f84ac663d3f(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_use_dense_27119, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                        else
                            __frontier_26996_to_sparse_27133 = glam_release!(__frontier_26996_to_sparse_27133, glam_args)
                        end
                    else
                        _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                        _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27020, 0), finch_size(G, 1), ))
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27119, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d80a6f3fe2f7489f85a9717bcf45ad3e(_frontier_alt_27020, G, _unvisited_alt_27036, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27119, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _unvisited_in_dense_27039, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), finch_size(G, 1))
                    end
                    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c1a1712383234cbaab1d7ec00398570b(__frontier_26996_use_dense_27119, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_in_dense_27087)
                    __frontier_26996_use_dense_27119 = glam_release!(__frontier_26996_use_dense_27119, glam_args)
                else
                    _push_pull_condition_27019 = glam_release!(_push_pull_condition_27019, glam_args)
                    ___frontier_26996_alt_27084_size_27135 = glam_size(__frontier_26996_alt_27084, 0)
                    ___frontier_26996_alt_27084_size_27136 = glam_size(__frontier_26996_alt_27084, 1)
                    __frontier_alt_27020_size_27137 = glam_size(_frontier_alt_27020, 0)
                    __unvisited_alt_27036_size_27138 = glam_size(_unvisited_alt_27036, 0)
                    __G_T_27007_size_27139 = glam_size(_G_T_27007, 0)
                    __unvisited_alt_27036_stored_27140 = glam_dimension_size(_unvisited_alt_27036, 1)
                    __frontier_alt_27020_size_27141 = glam_size(_frontier_alt_27020, 1)
                    __frontier_26996_est_27143 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26996_use_dense_27134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27134, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eed51434d025433086b7cf8fb02b8b8c(__frontier_alt_27020_size_27137, __unvisited_alt_27036_size_27138, __G_T_27007_size_27139, __unvisited_alt_27036_stored_27140, __frontier_alt_27020_size_27141, __G_T_27007_stored_27142, ___frontier_26996_alt_27084_size_27135, ___frontier_26996_alt_27084_size_27136, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_est_27143, __frontier_26996_use_dense_27134)
                    ___frontier_26996_alt_27084_size_27135 = glam_release!(___frontier_26996_alt_27084_size_27135, glam_args)
                    ___frontier_26996_alt_27084_size_27136 = glam_release!(___frontier_26996_alt_27084_size_27136, glam_args)
                    __G_T_27007_size_27139 = glam_release!(__G_T_27007_size_27139, glam_args)
                    __frontier_26996_est_27143 = glam_release!(__frontier_26996_est_27143, glam_args)
                    __frontier_alt_27020_size_27137 = glam_release!(__frontier_alt_27020_size_27137, glam_args)
                    __frontier_alt_27020_size_27141 = glam_release!(__frontier_alt_27020_size_27141, glam_args)
                    __unvisited_alt_27036_size_27138 = glam_release!(__unvisited_alt_27036_size_27138, glam_args)
                    __unvisited_alt_27036_stored_27140 = glam_release!(__unvisited_alt_27036_stored_27140, glam_args)
                    if __frontier_26996_use_dense_27134[]
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
                        __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
                        __frontier_26996_alt_27084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_27020, 0), finch_size(_G_T_27007, 0), ))
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_30566 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_26996_alt_27084_nnz_count_27088_local_30653 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26996_alt_27084_nnz_count_27088, ) = kernel_c89cbf42ed0b4d96b1e0b7e90c8a35cd(_frontier_alt_27020, _G_T_27007, _unvisited_alt_27036, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, _short_circuit_30566, ____frontier_26996_alt_27084_nnz_count_27088_local_30653, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), finch_size(_G_T_27007, 0))
                        ____frontier_26996_alt_27084_nnz_count_27088_local_30653 = glam_release!(____frontier_26996_alt_27084_nnz_count_27088_local_30653, glam_args)
                        __frontier_26996_use_dense_27134 = glam_release!(__frontier_26996_use_dense_27134, glam_args)
                        _short_circuit_30566 = glam_release!(_short_circuit_30566, glam_args)
                        ___frontier_26996_alt_27084_stored_27144 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
                        ___frontier_26996_alt_27084_stored_27145 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
                        ___frontier_26996_alt_27084_size_27146 = glam_size(__frontier_26996_alt_27084, 0)
                        ___frontier_26996_alt_27084_size_27147 = glam_size(__frontier_26996_alt_27084, 1)
                        __frontier_26996_use_dense_27134 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26996_to_sparse_27148 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_to_sparse_27148, __frontier_26996_use_dense_27134, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52d7dfe0806b4056aa7ed66cde449258(___frontier_26996_alt_27084_stored_27144, ___frontier_26996_alt_27084_stored_27145, ___frontier_26996_alt_27084_size_27146, ___frontier_26996_alt_27084_size_27147, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_use_dense_27134, __frontier_26996_to_sparse_27148)
                        ___frontier_26996_alt_27084_size_27146 = glam_release!(___frontier_26996_alt_27084_size_27146, glam_args)
                        ___frontier_26996_alt_27084_size_27147 = glam_release!(___frontier_26996_alt_27084_size_27147, glam_args)
                        ___frontier_26996_alt_27084_stored_27144 = glam_release!(___frontier_26996_alt_27084_stored_27144, glam_args)
                        ___frontier_26996_alt_27084_stored_27145 = glam_release!(___frontier_26996_alt_27084_stored_27145, glam_args)
                        if __frontier_26996_to_sparse_27148[]
                            __frontier_26996_to_sparse_27148 = glam_release!(__frontier_26996_to_sparse_27148, glam_args)
                            _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                            _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27134, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6ea541d3d8f42a797c83f84ac663d3f(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_use_dense_27134, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                        else
                            __frontier_26996_to_sparse_27148 = glam_release!(__frontier_26996_to_sparse_27148, glam_args)
                        end
                    else
                        _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                        _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27020, 0), finch_size(_G_T_27007, 0), ))
                        _short_circuit_30656 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27134, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_70f755cd70b0450cbea05f9ce78eef83(_frontier_alt_27020, _G_T_27007, _unvisited_alt_27036, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27134, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, _short_circuit_30656, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), finch_size(_G_T_27007, 0))
                        _short_circuit_30656 = glam_release!(_short_circuit_30656, glam_args)
                    end
                    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c1a1712383234cbaab1d7ec00398570b(__frontier_26996_use_dense_27134, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_in_dense_27087)
                    __frontier_26996_use_dense_27134 = glam_release!(__frontier_26996_use_dense_27134, glam_args)
                end
            end
        else
            _frontier_in_dense_27023 = glam_release!(_frontier_in_dense_27023, glam_args)
            _init_arg_27003 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_27003_local_27749 = Finch.Scalar{0, Int64}(0)
            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5daa78e35d9643d9b34c9b234ff059bf(paths, frontier, d, H, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, W, bc_update, nS0, unvisited, upd, _init_arg_27003, __init_arg_27003_local_27749, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_27003_local_27749 = glam_release!(__init_arg_27003_local_27749, glam_args)
            _init_arg_27003 = glam_release!(_init_arg_27003, glam_args)
            if _unvisited_in_dense_27039[]
                _unvisited_in_dense_27039 = glam_release!(_unvisited_in_dense_27039, glam_args)
                _unvisited_size_27063 = glam_size(unvisited, 0)
                _unvisited_size_27064 = glam_size(unvisited, 1)
                _unvisited_stored_27065 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                _unvisited_stored_27066 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                _unvisited_est_27067 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_27062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_de4bb62227a340c9a3e51eaa7f2acc54(_unvisited_stored_27065, _unvisited_stored_27066, _unvisited_size_27063, _unvisited_size_27064, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_27067, _unvisited_use_dense_27062)
                _unvisited_est_27067 = glam_release!(_unvisited_est_27067, glam_args)
                _unvisited_size_27063 = glam_release!(_unvisited_size_27063, glam_args)
                _unvisited_size_27064 = glam_release!(_unvisited_size_27064, glam_args)
                _unvisited_stored_27065 = glam_release!(_unvisited_stored_27065, glam_args)
                _unvisited_stored_27066 = glam_release!(_unvisited_stored_27066, glam_args)
                if _unvisited_use_dense_27062[]
                    _unvisited_nnz_delta_31170 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_31170_local_31256 = Finch.Scalar{0, Int64}(0)
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_27040, ) = kernel_afb1078decda494a866fe1b58619b3e6(unvisited, frontier, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_27040, _unvisited_nnz_delta_31170, __unvisited_nnz_delta_31170_local_31256, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_31170_local_31256 = glam_release!(__unvisited_nnz_delta_31170_local_31256, glam_args)
                    _unvisited_nnz_delta_31170 = glam_release!(_unvisited_nnz_delta_31170, glam_args)
                    _unvisited_use_dense_27062 = glam_release!(_unvisited_use_dense_27062, glam_args)
                    _unvisited_stored_27068 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                    _unvisited_stored_27069 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                    _unvisited_size_27070 = glam_size(unvisited, 0)
                    _unvisited_size_27071 = glam_size(unvisited, 1)
                    _unvisited_use_dense_27062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_27072 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_to_sparse_27072, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d33413fd5db54303a44fc1cc53bc667b(_unvisited_stored_27068, _unvisited_stored_27069, _unvisited_size_27070, _unvisited_size_27071, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_27062, _unvisited_to_sparse_27072)
                    _unvisited_size_27070 = glam_release!(_unvisited_size_27070, glam_args)
                    _unvisited_size_27071 = glam_release!(_unvisited_size_27071, glam_args)
                    _unvisited_stored_27068 = glam_release!(_unvisited_stored_27068, glam_args)
                    _unvisited_stored_27069 = glam_release!(_unvisited_stored_27069, glam_args)
                    if _unvisited_to_sparse_27072[]
                        _unvisited_to_sparse_27072 = glam_release!(_unvisited_to_sparse_27072, glam_args)
                        _unvisited_alt_27036 = glam_release!(_unvisited_alt_27036, glam_args)
                        _unvisited_alt_27036 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ace4347bbd684e33bb891e76009e4ead(unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27036, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_27072 = glam_release!(_unvisited_to_sparse_27072, glam_args)
                    end
                else
                    _unvisited_alt_27036 = glam_release!(_unvisited_alt_27036, glam_args)
                    _unvisited_alt_27036 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8b2df87d3a844b08cd8b61b46092025(unvisited, frontier, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_use_dense_27062, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_27036, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_27039 = glam_release!(_unvisited_in_dense_27039, glam_args)
                _unvisited_size_27073 = glam_size(unvisited, 0)
                _unvisited_size_27074 = glam_size(unvisited, 1)
                __unvisited_alt_27036_stored_27075 = glam_dimension_size(_unvisited_alt_27036, 0)
                __unvisited_alt_27036_stored_27076 = glam_dimension_size(_unvisited_alt_27036, 1)
                _unvisited_est_27077 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_27062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_de4bb62227a340c9a3e51eaa7f2acc54(__unvisited_alt_27036_stored_27075, __unvisited_alt_27036_stored_27076, _unvisited_size_27073, _unvisited_size_27074, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_27077, _unvisited_use_dense_27062)
                __unvisited_alt_27036_stored_27075 = glam_release!(__unvisited_alt_27036_stored_27075, glam_args)
                __unvisited_alt_27036_stored_27076 = glam_release!(__unvisited_alt_27036_stored_27076, glam_args)
                _unvisited_est_27077 = glam_release!(_unvisited_est_27077, glam_args)
                _unvisited_size_27073 = glam_release!(_unvisited_size_27073, glam_args)
                _unvisited_size_27074 = glam_release!(_unvisited_size_27074, glam_args)
                if _unvisited_use_dense_27062[]
                    _unvisited_nnz_count_27040 = glam_release!(_unvisited_nnz_count_27040, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_27036, 0), finch_size(_unvisited_alt_27036, 1), ))
                    _unvisited_nnz_count_27040 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_27040_local_31680 = Finch.Scalar{0, Int64}(0)
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_27040, ) = kernel_113fa88629a24b52a6d87a29b582005f(_unvisited_alt_27036, frontier, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_27040, __unvisited_nnz_count_27040_local_31680, finch_size(_unvisited_alt_27036, 0), finch_size(_unvisited_alt_27036, 1))
                    __unvisited_nnz_count_27040_local_31680 = glam_release!(__unvisited_nnz_count_27040_local_31680, glam_args)
                    _unvisited_use_dense_27062 = glam_release!(_unvisited_use_dense_27062, glam_args)
                    _unvisited_stored_27078 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                    _unvisited_stored_27079 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                    _unvisited_size_27080 = glam_size(unvisited, 0)
                    _unvisited_size_27081 = glam_size(unvisited, 1)
                    _unvisited_use_dense_27062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_27082 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_to_sparse_27082, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d33413fd5db54303a44fc1cc53bc667b(_unvisited_stored_27078, _unvisited_stored_27079, _unvisited_size_27080, _unvisited_size_27081, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_27062, _unvisited_to_sparse_27082)
                    _unvisited_size_27080 = glam_release!(_unvisited_size_27080, glam_args)
                    _unvisited_size_27081 = glam_release!(_unvisited_size_27081, glam_args)
                    _unvisited_stored_27078 = glam_release!(_unvisited_stored_27078, glam_args)
                    _unvisited_stored_27079 = glam_release!(_unvisited_stored_27079, glam_args)
                    if _unvisited_to_sparse_27082[]
                        _unvisited_to_sparse_27082 = glam_release!(_unvisited_to_sparse_27082, glam_args)
                        _unvisited_alt_27036 = glam_release!(_unvisited_alt_27036, glam_args)
                        _unvisited_alt_27036 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ace4347bbd684e33bb891e76009e4ead(unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27036, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_27082 = glam_release!(_unvisited_to_sparse_27082, glam_args)
                    end
                else
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6cdb0442bddf4e70be3586b0bffd0214(_unvisited_alt_27036, frontier, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_use_dense_27062, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_27036, 0), finch_size(_unvisited_alt_27036, 1))
                end
            end
            _unvisited_in_dense_27039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, _unvisited_use_dense_27062, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_71f02f31870f449b8a35d95daf545d24(_unvisited_use_dense_27062, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_27039)
            _frontier_stored_27008 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_27062[]
                _unvisited_use_dense_27062 = glam_release!(_unvisited_use_dense_27062, glam_args)
                _unvisited_stored_27009 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                _frontier_stored_27010 = glam_dimension_size(frontier, 1)
                _G_size_27011 = glam_size(G, 0)
                _unvisited_stored_27013 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                __G_T_27007_size_27014 = glam_size(_G_T_27007, 0)
                _frontier_size_27016 = glam_size(frontier, 1)
                _push_pull_cost_27017 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_27018 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_27019 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _push_pull_condition_27019, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ed7ec6557e940c8b3d03f3b494e257a(_frontier_stored_27008, _unvisited_stored_27009, _frontier_stored_27010, _G_size_27011, _G_stored_27012, _unvisited_stored_27013, __G_T_27007_size_27014, __G_T_27007_stored_27015, _frontier_size_27016, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_27017, _push_pull_cost_27018, _push_pull_condition_27019)
                __G_T_27007_size_27014 = glam_release!(__G_T_27007_size_27014, glam_args)
                _G_size_27011 = glam_release!(_G_size_27011, glam_args)
                _frontier_size_27016 = glam_release!(_frontier_size_27016, glam_args)
                _frontier_stored_27008 = glam_release!(_frontier_stored_27008, glam_args)
                _frontier_stored_27010 = glam_release!(_frontier_stored_27010, glam_args)
                _push_pull_cost_27017 = glam_release!(_push_pull_cost_27017, glam_args)
                _push_pull_cost_27018 = glam_release!(_push_pull_cost_27018, glam_args)
                _unvisited_stored_27009 = glam_release!(_unvisited_stored_27009, glam_args)
                _unvisited_stored_27013 = glam_release!(_unvisited_stored_27013, glam_args)
                if _push_pull_condition_27019[]
                    _push_pull_condition_27019 = glam_release!(_push_pull_condition_27019, glam_args)
                    ___frontier_26996_alt_27084_size_27150 = glam_size(__frontier_26996_alt_27084, 0)
                    ___frontier_26996_alt_27084_size_27151 = glam_size(__frontier_26996_alt_27084, 1)
                    _frontier_stored_27152 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_27153 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                    _frontier_stored_27154 = glam_dimension_size(frontier, 1)
                    _G_size_27155 = glam_size(G, 0)
                    _unvisited_stored_27157 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                    __frontier_26996_est_27158 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26996_use_dense_27149 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27149, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3943aa8501de4eed8fc5002d9257cb75(_frontier_stored_27152, _unvisited_stored_27153, _frontier_stored_27154, _G_size_27155, _G_stored_27156, _unvisited_stored_27157, ___frontier_26996_alt_27084_size_27150, ___frontier_26996_alt_27084_size_27151, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_est_27158, __frontier_26996_use_dense_27149)
                    ___frontier_26996_alt_27084_size_27150 = glam_release!(___frontier_26996_alt_27084_size_27150, glam_args)
                    ___frontier_26996_alt_27084_size_27151 = glam_release!(___frontier_26996_alt_27084_size_27151, glam_args)
                    __frontier_26996_est_27158 = glam_release!(__frontier_26996_est_27158, glam_args)
                    _G_size_27155 = glam_release!(_G_size_27155, glam_args)
                    _frontier_stored_27152 = glam_release!(_frontier_stored_27152, glam_args)
                    _frontier_stored_27154 = glam_release!(_frontier_stored_27154, glam_args)
                    _unvisited_stored_27153 = glam_release!(_unvisited_stored_27153, glam_args)
                    _unvisited_stored_27157 = glam_release!(_unvisited_stored_27157, glam_args)
                    if __frontier_26996_use_dense_27149[]
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
                        __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
                        __frontier_26996_alt_27084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_26996_alt_27084_nnz_count_27088_local_32216 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26996_alt_27084_nnz_count_27088, ) = kernel_575073994cc3479d9c945174031066d4(frontier, G, unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, H, W, bc_update, d, nS0, paths, upd, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, ____frontier_26996_alt_27084_nnz_count_27088_local_32216, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_26996_alt_27084_nnz_count_27088_local_32216 = glam_release!(____frontier_26996_alt_27084_nnz_count_27088_local_32216, glam_args)
                        __frontier_26996_use_dense_27149 = glam_release!(__frontier_26996_use_dense_27149, glam_args)
                        ___frontier_26996_alt_27084_stored_27159 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
                        ___frontier_26996_alt_27084_stored_27160 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
                        ___frontier_26996_alt_27084_size_27161 = glam_size(__frontier_26996_alt_27084, 0)
                        ___frontier_26996_alt_27084_size_27162 = glam_size(__frontier_26996_alt_27084, 1)
                        __frontier_26996_use_dense_27149 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26996_to_sparse_27163 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_to_sparse_27163, __frontier_26996_use_dense_27149, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52d7dfe0806b4056aa7ed66cde449258(___frontier_26996_alt_27084_stored_27159, ___frontier_26996_alt_27084_stored_27160, ___frontier_26996_alt_27084_size_27161, ___frontier_26996_alt_27084_size_27162, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_use_dense_27149, __frontier_26996_to_sparse_27163)
                        ___frontier_26996_alt_27084_size_27161 = glam_release!(___frontier_26996_alt_27084_size_27161, glam_args)
                        ___frontier_26996_alt_27084_size_27162 = glam_release!(___frontier_26996_alt_27084_size_27162, glam_args)
                        ___frontier_26996_alt_27084_stored_27159 = glam_release!(___frontier_26996_alt_27084_stored_27159, glam_args)
                        ___frontier_26996_alt_27084_stored_27160 = glam_release!(___frontier_26996_alt_27084_stored_27160, glam_args)
                        if __frontier_26996_to_sparse_27163[]
                            __frontier_26996_to_sparse_27163 = glam_release!(__frontier_26996_to_sparse_27163, glam_args)
                            _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                            _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27149, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6ea541d3d8f42a797c83f84ac663d3f(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_use_dense_27149, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                        else
                            __frontier_26996_to_sparse_27163 = glam_release!(__frontier_26996_to_sparse_27163, glam_args)
                        end
                    else
                        _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                        _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27149, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ac12873cf2ab468a9826034a41eebb21(frontier, G, unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27149, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, H, W, bc_update, d, nS0, paths, upd, _frontier_26996, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c1a1712383234cbaab1d7ec00398570b(__frontier_26996_use_dense_27149, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_in_dense_27087)
                    __frontier_26996_use_dense_27149 = glam_release!(__frontier_26996_use_dense_27149, glam_args)
                else
                    _push_pull_condition_27019 = glam_release!(_push_pull_condition_27019, glam_args)
                    ___frontier_26996_alt_27084_size_27165 = glam_size(__frontier_26996_alt_27084, 0)
                    ___frontier_26996_alt_27084_size_27166 = glam_size(__frontier_26996_alt_27084, 1)
                    _frontier_stored_27167 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_27168 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 0)
                    __G_T_27007_size_27169 = glam_size(_G_T_27007, 0)
                    _unvisited_stored_27170 = glam_nnz(unvisited, _unvisited_nnz_count_27040, 1)
                    _frontier_stored_27171 = glam_dimension_size(frontier, 1)
                    _frontier_size_27173 = glam_size(frontier, 1)
                    __frontier_26996_est_27174 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26996_use_dense_27164 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27164, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_43a872490dea47c28d4effbdb865c83d(_frontier_stored_27167, _unvisited_stored_27168, __G_T_27007_size_27169, _unvisited_stored_27170, _frontier_stored_27171, __G_T_27007_stored_27172, _frontier_size_27173, ___frontier_26996_alt_27084_size_27165, ___frontier_26996_alt_27084_size_27166, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_est_27174, __frontier_26996_use_dense_27164)
                    ___frontier_26996_alt_27084_size_27165 = glam_release!(___frontier_26996_alt_27084_size_27165, glam_args)
                    ___frontier_26996_alt_27084_size_27166 = glam_release!(___frontier_26996_alt_27084_size_27166, glam_args)
                    __G_T_27007_size_27169 = glam_release!(__G_T_27007_size_27169, glam_args)
                    __frontier_26996_est_27174 = glam_release!(__frontier_26996_est_27174, glam_args)
                    _frontier_size_27173 = glam_release!(_frontier_size_27173, glam_args)
                    _frontier_stored_27167 = glam_release!(_frontier_stored_27167, glam_args)
                    _frontier_stored_27171 = glam_release!(_frontier_stored_27171, glam_args)
                    _unvisited_stored_27168 = glam_release!(_unvisited_stored_27168, glam_args)
                    _unvisited_stored_27170 = glam_release!(_unvisited_stored_27170, glam_args)
                    if __frontier_26996_use_dense_27164[]
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
                        __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
                        __frontier_26996_alt_27084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_27007, 0), ))
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_32659 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_26996_alt_27084_nnz_count_27088_local_32746 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26996_alt_27084_nnz_count_27088, ) = kernel_4ddf89047bca4fdcb096e5155bbfc624(frontier, _G_T_27007, unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, upd, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, _short_circuit_32659, ____frontier_26996_alt_27084_nnz_count_27088_local_32746, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_27007, 0))
                        ____frontier_26996_alt_27084_nnz_count_27088_local_32746 = glam_release!(____frontier_26996_alt_27084_nnz_count_27088_local_32746, glam_args)
                        __frontier_26996_use_dense_27164 = glam_release!(__frontier_26996_use_dense_27164, glam_args)
                        _short_circuit_32659 = glam_release!(_short_circuit_32659, glam_args)
                        ___frontier_26996_alt_27084_stored_27175 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
                        ___frontier_26996_alt_27084_stored_27176 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
                        ___frontier_26996_alt_27084_size_27177 = glam_size(__frontier_26996_alt_27084, 0)
                        ___frontier_26996_alt_27084_size_27178 = glam_size(__frontier_26996_alt_27084, 1)
                        __frontier_26996_use_dense_27164 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26996_to_sparse_27179 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_to_sparse_27179, __frontier_26996_use_dense_27164, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52d7dfe0806b4056aa7ed66cde449258(___frontier_26996_alt_27084_stored_27175, ___frontier_26996_alt_27084_stored_27176, ___frontier_26996_alt_27084_size_27177, ___frontier_26996_alt_27084_size_27178, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_use_dense_27164, __frontier_26996_to_sparse_27179)
                        ___frontier_26996_alt_27084_size_27177 = glam_release!(___frontier_26996_alt_27084_size_27177, glam_args)
                        ___frontier_26996_alt_27084_size_27178 = glam_release!(___frontier_26996_alt_27084_size_27178, glam_args)
                        ___frontier_26996_alt_27084_stored_27175 = glam_release!(___frontier_26996_alt_27084_stored_27175, glam_args)
                        ___frontier_26996_alt_27084_stored_27176 = glam_release!(___frontier_26996_alt_27084_stored_27176, glam_args)
                        if __frontier_26996_to_sparse_27179[]
                            __frontier_26996_to_sparse_27179 = glam_release!(__frontier_26996_to_sparse_27179, glam_args)
                            _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                            _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27164, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6ea541d3d8f42a797c83f84ac663d3f(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_use_dense_27164, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                        else
                            __frontier_26996_to_sparse_27179 = glam_release!(__frontier_26996_to_sparse_27179, glam_args)
                        end
                    else
                        _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                        _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_27007, 0), ))
                        _short_circuit_32749 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27164, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f2eb912748d3478489a8bae3ffa60797(frontier, _G_T_27007, unvisited, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27164, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, upd, _frontier_26996, _short_circuit_32749, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_27007, 0))
                        _short_circuit_32749 = glam_release!(_short_circuit_32749, glam_args)
                    end
                    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c1a1712383234cbaab1d7ec00398570b(__frontier_26996_use_dense_27164, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_in_dense_27087)
                    __frontier_26996_use_dense_27164 = glam_release!(__frontier_26996_use_dense_27164, glam_args)
                end
            else
                _unvisited_use_dense_27062 = glam_release!(_unvisited_use_dense_27062, glam_args)
                _unvisited_stored_27009 = glam_dimension_size(_unvisited_alt_27036, 0)
                _frontier_stored_27010 = glam_dimension_size(frontier, 1)
                _G_size_27011 = glam_size(G, 0)
                _unvisited_stored_27013 = glam_dimension_size(_unvisited_alt_27036, 1)
                __G_T_27007_size_27014 = glam_size(_G_T_27007, 0)
                _frontier_size_27016 = glam_size(frontier, 1)
                _push_pull_cost_27017 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_27018 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_27019 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _push_pull_condition_27019, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ed7ec6557e940c8b3d03f3b494e257a(_frontier_stored_27008, _unvisited_stored_27009, _frontier_stored_27010, _G_size_27011, _G_stored_27012, _unvisited_stored_27013, __G_T_27007_size_27014, __G_T_27007_stored_27015, _frontier_size_27016, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_27017, _push_pull_cost_27018, _push_pull_condition_27019)
                __G_T_27007_size_27014 = glam_release!(__G_T_27007_size_27014, glam_args)
                _G_size_27011 = glam_release!(_G_size_27011, glam_args)
                _frontier_size_27016 = glam_release!(_frontier_size_27016, glam_args)
                _frontier_stored_27008 = glam_release!(_frontier_stored_27008, glam_args)
                _frontier_stored_27010 = glam_release!(_frontier_stored_27010, glam_args)
                _push_pull_cost_27017 = glam_release!(_push_pull_cost_27017, glam_args)
                _push_pull_cost_27018 = glam_release!(_push_pull_cost_27018, glam_args)
                _unvisited_stored_27009 = glam_release!(_unvisited_stored_27009, glam_args)
                _unvisited_stored_27013 = glam_release!(_unvisited_stored_27013, glam_args)
                if _push_pull_condition_27019[]
                    _push_pull_condition_27019 = glam_release!(_push_pull_condition_27019, glam_args)
                    ___frontier_26996_alt_27084_size_27181 = glam_size(__frontier_26996_alt_27084, 0)
                    ___frontier_26996_alt_27084_size_27182 = glam_size(__frontier_26996_alt_27084, 1)
                    _frontier_stored_27183 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_27036_size_27184 = glam_size(_unvisited_alt_27036, 0)
                    _frontier_stored_27185 = glam_dimension_size(frontier, 1)
                    _G_size_27186 = glam_size(G, 0)
                    __unvisited_alt_27036_stored_27188 = glam_dimension_size(_unvisited_alt_27036, 1)
                    __frontier_26996_est_27189 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26996_use_dense_27180 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27180, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8d921497b7c645f18ef38fc000865cc6(_frontier_stored_27183, __unvisited_alt_27036_size_27184, _frontier_stored_27185, _G_size_27186, _G_stored_27187, __unvisited_alt_27036_stored_27188, ___frontier_26996_alt_27084_size_27181, ___frontier_26996_alt_27084_size_27182, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_est_27189, __frontier_26996_use_dense_27180)
                    ___frontier_26996_alt_27084_size_27181 = glam_release!(___frontier_26996_alt_27084_size_27181, glam_args)
                    ___frontier_26996_alt_27084_size_27182 = glam_release!(___frontier_26996_alt_27084_size_27182, glam_args)
                    __frontier_26996_est_27189 = glam_release!(__frontier_26996_est_27189, glam_args)
                    __unvisited_alt_27036_size_27184 = glam_release!(__unvisited_alt_27036_size_27184, glam_args)
                    __unvisited_alt_27036_stored_27188 = glam_release!(__unvisited_alt_27036_stored_27188, glam_args)
                    _G_size_27186 = glam_release!(_G_size_27186, glam_args)
                    _frontier_stored_27183 = glam_release!(_frontier_stored_27183, glam_args)
                    _frontier_stored_27185 = glam_release!(_frontier_stored_27185, glam_args)
                    if __frontier_26996_use_dense_27180[]
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
                        __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
                        __frontier_26996_alt_27084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_26996_alt_27084_nnz_count_27088_local_33375 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26996_alt_27084_nnz_count_27088, ) = kernel_6cf086e4281041f68fe5aa4983aaec3e(frontier, G, _unvisited_alt_27036, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_in_dense_27039, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, ____frontier_26996_alt_27084_nnz_count_27088_local_33375, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_26996_alt_27084_nnz_count_27088_local_33375 = glam_release!(____frontier_26996_alt_27084_nnz_count_27088_local_33375, glam_args)
                        __frontier_26996_use_dense_27180 = glam_release!(__frontier_26996_use_dense_27180, glam_args)
                        ___frontier_26996_alt_27084_stored_27190 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
                        ___frontier_26996_alt_27084_stored_27191 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
                        ___frontier_26996_alt_27084_size_27192 = glam_size(__frontier_26996_alt_27084, 0)
                        ___frontier_26996_alt_27084_size_27193 = glam_size(__frontier_26996_alt_27084, 1)
                        __frontier_26996_use_dense_27180 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26996_to_sparse_27194 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_to_sparse_27194, __frontier_26996_use_dense_27180, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52d7dfe0806b4056aa7ed66cde449258(___frontier_26996_alt_27084_stored_27190, ___frontier_26996_alt_27084_stored_27191, ___frontier_26996_alt_27084_size_27192, ___frontier_26996_alt_27084_size_27193, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_use_dense_27180, __frontier_26996_to_sparse_27194)
                        ___frontier_26996_alt_27084_size_27192 = glam_release!(___frontier_26996_alt_27084_size_27192, glam_args)
                        ___frontier_26996_alt_27084_size_27193 = glam_release!(___frontier_26996_alt_27084_size_27193, glam_args)
                        ___frontier_26996_alt_27084_stored_27190 = glam_release!(___frontier_26996_alt_27084_stored_27190, glam_args)
                        ___frontier_26996_alt_27084_stored_27191 = glam_release!(___frontier_26996_alt_27084_stored_27191, glam_args)
                        if __frontier_26996_to_sparse_27194[]
                            __frontier_26996_to_sparse_27194 = glam_release!(__frontier_26996_to_sparse_27194, glam_args)
                            _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                            _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27180, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6ea541d3d8f42a797c83f84ac663d3f(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_use_dense_27180, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                        else
                            __frontier_26996_to_sparse_27194 = glam_release!(__frontier_26996_to_sparse_27194, glam_args)
                        end
                    else
                        _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                        _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27180, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8531b64b7487454db2a6e500ab6e8dd9(frontier, G, _unvisited_alt_27036, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27180, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_in_dense_27039, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_26996, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c1a1712383234cbaab1d7ec00398570b(__frontier_26996_use_dense_27180, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_in_dense_27087)
                    __frontier_26996_use_dense_27180 = glam_release!(__frontier_26996_use_dense_27180, glam_args)
                else
                    _push_pull_condition_27019 = glam_release!(_push_pull_condition_27019, glam_args)
                    ___frontier_26996_alt_27084_size_27196 = glam_size(__frontier_26996_alt_27084, 0)
                    ___frontier_26996_alt_27084_size_27197 = glam_size(__frontier_26996_alt_27084, 1)
                    _frontier_stored_27198 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_27036_size_27199 = glam_size(_unvisited_alt_27036, 0)
                    __G_T_27007_size_27200 = glam_size(_G_T_27007, 0)
                    __unvisited_alt_27036_stored_27201 = glam_dimension_size(_unvisited_alt_27036, 1)
                    _frontier_stored_27202 = glam_dimension_size(frontier, 1)
                    _frontier_size_27204 = glam_size(frontier, 1)
                    __frontier_26996_est_27205 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26996_use_dense_27195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27195, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f3f0a61335fb445d902be7c90d42604b(_frontier_stored_27198, __unvisited_alt_27036_size_27199, __G_T_27007_size_27200, __unvisited_alt_27036_stored_27201, _frontier_stored_27202, __G_T_27007_stored_27203, _frontier_size_27204, ___frontier_26996_alt_27084_size_27196, ___frontier_26996_alt_27084_size_27197, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_est_27205, __frontier_26996_use_dense_27195)
                    ___frontier_26996_alt_27084_size_27196 = glam_release!(___frontier_26996_alt_27084_size_27196, glam_args)
                    ___frontier_26996_alt_27084_size_27197 = glam_release!(___frontier_26996_alt_27084_size_27197, glam_args)
                    __G_T_27007_size_27200 = glam_release!(__G_T_27007_size_27200, glam_args)
                    __frontier_26996_est_27205 = glam_release!(__frontier_26996_est_27205, glam_args)
                    __unvisited_alt_27036_size_27199 = glam_release!(__unvisited_alt_27036_size_27199, glam_args)
                    __unvisited_alt_27036_stored_27201 = glam_release!(__unvisited_alt_27036_stored_27201, glam_args)
                    _frontier_size_27204 = glam_release!(_frontier_size_27204, glam_args)
                    _frontier_stored_27198 = glam_release!(_frontier_stored_27198, glam_args)
                    _frontier_stored_27202 = glam_release!(_frontier_stored_27202, glam_args)
                    if __frontier_26996_use_dense_27195[]
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
                        __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
                        __frontier_26996_alt_27084 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_27007, 0), ))
                        ___frontier_26996_alt_27084_nnz_count_27088 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_33818 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_26996_alt_27084_nnz_count_27088_local_33905 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26996_alt_27084_nnz_count_27088, ) = kernel_578a9098b340476a843bb917163b80cd(frontier, _G_T_27007, _unvisited_alt_27036, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, _short_circuit_33818, ____frontier_26996_alt_27084_nnz_count_27088_local_33905, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_27007, 0))
                        ____frontier_26996_alt_27084_nnz_count_27088_local_33905 = glam_release!(____frontier_26996_alt_27084_nnz_count_27088_local_33905, glam_args)
                        __frontier_26996_use_dense_27195 = glam_release!(__frontier_26996_use_dense_27195, glam_args)
                        _short_circuit_33818 = glam_release!(_short_circuit_33818, glam_args)
                        ___frontier_26996_alt_27084_stored_27206 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
                        ___frontier_26996_alt_27084_stored_27207 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
                        ___frontier_26996_alt_27084_size_27208 = glam_size(__frontier_26996_alt_27084, 0)
                        ___frontier_26996_alt_27084_size_27209 = glam_size(__frontier_26996_alt_27084, 1)
                        __frontier_26996_use_dense_27195 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26996_to_sparse_27210 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_to_sparse_27210, __frontier_26996_use_dense_27195, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_52d7dfe0806b4056aa7ed66cde449258(___frontier_26996_alt_27084_stored_27206, ___frontier_26996_alt_27084_stored_27207, ___frontier_26996_alt_27084_size_27208, ___frontier_26996_alt_27084_size_27209, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_use_dense_27195, __frontier_26996_to_sparse_27210)
                        ___frontier_26996_alt_27084_size_27208 = glam_release!(___frontier_26996_alt_27084_size_27208, glam_args)
                        ___frontier_26996_alt_27084_size_27209 = glam_release!(___frontier_26996_alt_27084_size_27209, glam_args)
                        ___frontier_26996_alt_27084_stored_27206 = glam_release!(___frontier_26996_alt_27084_stored_27206, glam_args)
                        ___frontier_26996_alt_27084_stored_27207 = glam_release!(___frontier_26996_alt_27084_stored_27207, glam_args)
                        if __frontier_26996_to_sparse_27210[]
                            __frontier_26996_to_sparse_27210 = glam_release!(__frontier_26996_to_sparse_27210, glam_args)
                            _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                            _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27195, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c6ea541d3d8f42a797c83f84ac663d3f(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_use_dense_27195, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26996, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                        else
                            __frontier_26996_to_sparse_27210 = glam_release!(__frontier_26996_to_sparse_27210, glam_args)
                        end
                    else
                        _frontier_26996 = glam_release!(_frontier_26996, glam_args)
                        _frontier_26996 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_27007, 0), ))
                        _short_circuit_33908 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27195, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_443e93f61f5e479ea4ee2257cb1f09b4(frontier, _G_T_27007, _unvisited_alt_27036, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_use_dense_27195, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_26996, _short_circuit_33908, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_27007, 0))
                        _short_circuit_33908 = glam_release!(_short_circuit_33908, glam_args)
                    end
                    __frontier_26996_in_dense_27087 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c1a1712383234cbaab1d7ec00398570b(__frontier_26996_use_dense_27195, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26996_in_dense_27087)
                    __frontier_26996_use_dense_27195 = glam_release!(__frontier_26996_use_dense_27195, glam_args)
                end
            end
        end
        __frontier_alt_27020_size_27026 = glam_size(_frontier_alt_27020, 0)
        __frontier_alt_27020_size_27027 = glam_size(_frontier_alt_27020, 1)
        if __frontier_26996_in_dense_27087[]
            __frontier_26996_stored_27028 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 0)
            __frontier_26996_stored_27029 = glam_nnz(__frontier_26996_alt_27084, ___frontier_26996_alt_27084_nnz_count_27088, 1)
            _frontier_est_27030 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_27025 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fea55f8d1b124480883478c8ce106b8b(__frontier_26996_stored_27028, __frontier_26996_stored_27029, __frontier_alt_27020_size_27026, __frontier_alt_27020_size_27027, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_27030, _frontier_use_dense_27025)
            __frontier_26996_stored_27028 = glam_release!(__frontier_26996_stored_27028, glam_args)
            __frontier_26996_stored_27029 = glam_release!(__frontier_26996_stored_27029, glam_args)
            __frontier_alt_27020_size_27026 = glam_release!(__frontier_alt_27020_size_27026, glam_args)
            __frontier_alt_27020_size_27027 = glam_release!(__frontier_alt_27020_size_27027, glam_args)
            _frontier_est_27030 = glam_release!(_frontier_est_27030, glam_args)
            if _frontier_use_dense_27025[]
                __frontier_alt_27020_nnz_count_27024 = glam_release!(__frontier_alt_27020_nnz_count_27024, glam_args)
                _frontier_alt_27020 = glam_release!(_frontier_alt_27020, glam_args)
                _frontier_alt_27020 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                __frontier_alt_27020_nnz_count_27024 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_27020_nnz_count_27024_local_34515 = Finch.Scalar{0, Int64}(0)
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_27020_nnz_count_27024, ) = kernel_e6c8b002f79e4009b55e49e4df81ef8a(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, ___frontier_alt_27020_nnz_count_27024_local_34515, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                ___frontier_alt_27020_nnz_count_27024_local_34515 = glam_release!(___frontier_alt_27020_nnz_count_27024_local_34515, glam_args)
                _frontier_use_dense_27025 = glam_release!(_frontier_use_dense_27025, glam_args)
                __frontier_alt_27020_stored_27031 = glam_nnz(_frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, 0)
                __frontier_alt_27020_stored_27032 = glam_nnz(_frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, 1)
                __frontier_alt_27020_size_27033 = glam_size(_frontier_alt_27020, 0)
                __frontier_alt_27020_size_27034 = glam_size(_frontier_alt_27020, 1)
                _frontier_use_dense_27025 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_27035 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_to_sparse_27035, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ab0b3b865ca54567ad5406b76cfbab0a(__frontier_alt_27020_stored_27031, __frontier_alt_27020_stored_27032, __frontier_alt_27020_size_27033, __frontier_alt_27020_size_27034, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_27025, _frontier_to_sparse_27035)
                __frontier_alt_27020_size_27033 = glam_release!(__frontier_alt_27020_size_27033, glam_args)
                __frontier_alt_27020_size_27034 = glam_release!(__frontier_alt_27020_size_27034, glam_args)
                __frontier_alt_27020_stored_27031 = glam_release!(__frontier_alt_27020_stored_27031, glam_args)
                __frontier_alt_27020_stored_27032 = glam_release!(__frontier_alt_27020_stored_27032, glam_args)
                if _frontier_to_sparse_27035[]
                    _frontier_to_sparse_27035 = glam_release!(_frontier_to_sparse_27035, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5227278d2a4d4d2fa8934e5e2cec1398(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
                else
                    _frontier_to_sparse_27035 = glam_release!(_frontier_to_sparse_27035, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1), ))
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5227278d2a4d4d2fa8934e5e2cec1398(__frontier_26996_alt_27084, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_26996_alt_27084, 0), finch_size(__frontier_26996_alt_27084, 1))
            end
        else
            __frontier_26996_stored_27028 = glam_dimension_size(_frontier_26996, 0)
            __frontier_26996_stored_27029 = glam_dimension_size(_frontier_26996, 1)
            _frontier_est_27030 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_27025 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fea55f8d1b124480883478c8ce106b8b(__frontier_26996_stored_27028, __frontier_26996_stored_27029, __frontier_alt_27020_size_27026, __frontier_alt_27020_size_27027, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_27030, _frontier_use_dense_27025)
            __frontier_26996_stored_27028 = glam_release!(__frontier_26996_stored_27028, glam_args)
            __frontier_26996_stored_27029 = glam_release!(__frontier_26996_stored_27029, glam_args)
            __frontier_alt_27020_size_27026 = glam_release!(__frontier_alt_27020_size_27026, glam_args)
            __frontier_alt_27020_size_27027 = glam_release!(__frontier_alt_27020_size_27027, glam_args)
            _frontier_est_27030 = glam_release!(_frontier_est_27030, glam_args)
            if _frontier_use_dense_27025[]
                __frontier_alt_27020_nnz_count_27024 = glam_release!(__frontier_alt_27020_nnz_count_27024, glam_args)
                _frontier_alt_27020 = glam_release!(_frontier_alt_27020, glam_args)
                _frontier_alt_27020 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_26996, 0), finch_size(_frontier_26996, 1), ))
                __frontier_alt_27020_nnz_count_27024 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_27020_nnz_count_27024_local_34959 = Finch.Scalar{0, Int64}(0)
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_27020_nnz_count_27024, ) = kernel_e941ef8dd6154d0fb2b61809b6ca6d57(_frontier_26996, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, ___frontier_alt_27020_nnz_count_27024_local_34959, finch_size(_frontier_26996, 0), finch_size(_frontier_26996, 1))
                ___frontier_alt_27020_nnz_count_27024_local_34959 = glam_release!(___frontier_alt_27020_nnz_count_27024_local_34959, glam_args)
                _frontier_use_dense_27025 = glam_release!(_frontier_use_dense_27025, glam_args)
                __frontier_alt_27020_stored_27031 = glam_nnz(_frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, 0)
                __frontier_alt_27020_stored_27032 = glam_nnz(_frontier_alt_27020, __frontier_alt_27020_nnz_count_27024, 1)
                __frontier_alt_27020_size_27033 = glam_size(_frontier_alt_27020, 0)
                __frontier_alt_27020_size_27034 = glam_size(_frontier_alt_27020, 1)
                _frontier_use_dense_27025 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_27035 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_to_sparse_27035, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ab0b3b865ca54567ad5406b76cfbab0a(__frontier_alt_27020_stored_27031, __frontier_alt_27020_stored_27032, __frontier_alt_27020_size_27033, __frontier_alt_27020_size_27034, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_27025, _frontier_to_sparse_27035)
                __frontier_alt_27020_size_27033 = glam_release!(__frontier_alt_27020_size_27033, glam_args)
                __frontier_alt_27020_size_27034 = glam_release!(__frontier_alt_27020_size_27034, glam_args)
                __frontier_alt_27020_stored_27031 = glam_release!(__frontier_alt_27020_stored_27031, glam_args)
                __frontier_alt_27020_stored_27032 = glam_release!(__frontier_alt_27020_stored_27032, glam_args)
                if _frontier_to_sparse_27035[]
                    _frontier_to_sparse_27035 = glam_release!(_frontier_to_sparse_27035, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1), ))
                    (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a81e50cbf3f04bc38d88a73a63779543(_frontier_alt_27020, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1))
                else
                    _frontier_to_sparse_27035 = glam_release!(_frontier_to_sparse_27035, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_26996, 0), finch_size(_frontier_26996, 1), ))
                (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_39f2a3a61cc641458b82790d755bce8d(_frontier_26996, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_alt_27020, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_26996, 0), finch_size(_frontier_26996, 1))
            end
        end
        _frontier_in_dense_27023 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _frontier_use_dense_27025, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_231ffd40a6fe4042ae8d28b4fe9b2883(_frontier_use_dense_27025, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_27023)
        if _frontier_use_dense_27025[]
            _frontier_use_dense_27025 = glam_release!(_frontier_use_dense_27025, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35312 = Finch.Scalar{false, Bool}(false)
            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_6a921960a9bc4391be66c3eacf686ad4(_frontier_alt_27020, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35312, finch_size(_frontier_alt_27020, 0), finch_size(_frontier_alt_27020, 1))
            _nonempty_local_35312 = glam_release!(_nonempty_local_35312, glam_args)
        else
            _frontier_use_dense_27025 = glam_release!(_frontier_use_dense_27025, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35402 = Finch.Scalar{false, Bool}(false)
            (__G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_c97136cca9774e1d8ba0e3913e2b8f05(frontier, __G_T_27007_stored_27015, __G_T_27007_stored_27112, __G_T_27007_stored_27142, __G_T_27007_stored_27172, __G_T_27007_stored_27203, __frontier_26996_alt_27084, __frontier_26996_in_dense_27087, _G_T_27007, _G_stored_27012, _G_stored_27096, _G_stored_27126, _G_stored_27156, _G_stored_27187, _frontier_26996, _frontier_alt_27020, _frontier_in_dense_27023, _unvisited_alt_27036, _unvisited_in_dense_27039, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35402, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_35402 = glam_release!(_nonempty_local_35402, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_26996_alt_27084_nnz_count_27088 = glam_release!(___frontier_26996_alt_27084_nnz_count_27088, glam_args)
    __G_T_27007_stored_27015 = glam_release!(__G_T_27007_stored_27015, glam_args)
    __G_T_27007_stored_27112 = glam_release!(__G_T_27007_stored_27112, glam_args)
    __G_T_27007_stored_27142 = glam_release!(__G_T_27007_stored_27142, glam_args)
    __G_T_27007_stored_27172 = glam_release!(__G_T_27007_stored_27172, glam_args)
    __G_T_27007_stored_27203 = glam_release!(__G_T_27007_stored_27203, glam_args)
    __frontier_26996_alt_27084 = glam_release!(__frontier_26996_alt_27084, glam_args)
    __frontier_alt_27020_nnz_count_27024 = glam_release!(__frontier_alt_27020_nnz_count_27024, glam_args)
    _G_T_27007 = glam_release!(_G_T_27007, glam_args)
    _G_stored_27012 = glam_release!(_G_stored_27012, glam_args)
    _G_stored_27096 = glam_release!(_G_stored_27096, glam_args)
    _G_stored_27126 = glam_release!(_G_stored_27126, glam_args)
    _G_stored_27156 = glam_release!(_G_stored_27156, glam_args)
    _G_stored_27187 = glam_release!(_G_stored_27187, glam_args)
    _frontier_26996 = glam_release!(_frontier_26996, glam_args)
    _frontier_alt_27020 = glam_release!(_frontier_alt_27020, glam_args)
    _unvisited_alt_27036 = glam_release!(_unvisited_alt_27036, glam_args)
    _unvisited_nnz_count_27040 = glam_release!(_unvisited_nnz_count_27040, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_27023[]
        _frontier_in_dense_27023 = glam_release!(_frontier_in_dense_27023, glam_args)
    else
        _frontier_in_dense_27023 = glam_release!(_frontier_in_dense_27023, glam_args)
    end
    _unvisited_in_alt_27083 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_26996_in_dense_27087, _unvisited_in_alt_27083, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_944b13be76a54b40ac760dfbfe11cae9(_unvisited_in_dense_27039, __frontier_26996_in_dense_27087, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_27083)
    _unvisited_in_dense_27039 = glam_release!(_unvisited_in_dense_27039, glam_args)
    if _unvisited_in_alt_27083[]
        _unvisited_in_alt_27083 = glam_release!(_unvisited_in_alt_27083, glam_args)
    else
        _unvisited_in_alt_27083 = glam_release!(_unvisited_in_alt_27083, glam_args)
    end
    if __frontier_26996_in_dense_27087[]
        __frontier_26996_in_dense_27087 = glam_release!(__frontier_26996_in_dense_27087, glam_args)
    else
        __frontier_26996_in_dense_27087 = glam_release!(__frontier_26996_in_dense_27087, glam_args)
    end
    _condition_27004 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_27004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_336e5efb0acc4629b49d203ae4421c1b(bc_update, d, G, H, W, nS0, paths, upd, _condition_27004, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_27212 = glam_size(W, 0)
    _init_arg_27213 = glam_size(W, 1)
    _W_alt_27211 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27212[]) * Int(_init_arg_27213[]))), Int(_init_arg_27213[])), Int(_init_arg_27212[])))
    _init_arg_27212 = glam_release!(_init_arg_27212, glam_args)
    _init_arg_27213 = glam_release!(_init_arg_27213, glam_args)
    __W_alt_27211_nnz_count_27215 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_27211_nnz_count_27215 = glam_release!(__W_alt_27211_nnz_count_27215, glam_args)
    _W_in_dense_27214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_27211, _W_in_dense_27214, _condition_27004, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3a7a2d7b72034341bc0bff95490ad540(_W_alt_27211, _condition_27004, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_27214)
    _init_arg_27228 = glam_size(upd, 0)
    _init_arg_27229 = glam_size(upd, 1)
    _upd_alt_27227 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27228[]) * Int(_init_arg_27229[]))), Int(_init_arg_27229[])), Int(_init_arg_27228[])))
    _init_arg_27228 = glam_release!(_init_arg_27228, glam_args)
    _init_arg_27229 = glam_release!(_init_arg_27229, glam_args)
    __upd_alt_27227_nnz_count_27231 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_27227_nnz_count_27231 = glam_release!(__upd_alt_27227_nnz_count_27231, glam_args)
    _upd_in_dense_27230 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_27211, _W_in_dense_27214, _condition_27004, _upd_alt_27227, _upd_in_dense_27230, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_659617851b1f417ba136ad1d437b52a5(_W_alt_27211, _W_in_dense_27214, _condition_27004, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27230)
    while _condition_27004[]
        _condition_27004 = glam_release!(_condition_27004, glam_args)
        _H_size_26991 = glam_size(H, 1)
        _W_in_dense_27214 = glam_release!(_W_in_dense_27214, glam_args)
        _upd_in_dense_27230 = glam_release!(_upd_in_dense_27230, glam_args)
        _H_size_26992 = glam_size(H, 2)
        _H_slice_26990 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_26992[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_26991[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_26991[])))
        _init_arg_27005 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_27005_local_35602 = Finch.Scalar{0, Int64}(0)
        (_H_size_26991, _H_size_26992, _H_slice_26990, _W_alt_27211, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_804bd661d8804680890cde826ce62f21(d, _H_slice_26990, H, _H_size_26991, _H_size_26992, _W_alt_27211, _upd_alt_27227, G, W, bc_update, nS0, paths, upd, _init_arg_27005, __init_arg_27005_local_35602, finch_size(H, 1), finch_size(H, 2))
        __init_arg_27005_local_35602 = glam_release!(__init_arg_27005_local_35602, glam_args)
        _init_arg_27005 = glam_release!(_init_arg_27005, glam_args)
        __W_alt_27211_size_27217 = glam_size(_W_alt_27211, 0)
        __W_alt_27211_size_27218 = glam_size(_W_alt_27211, 1)
        __H_slice_26990_stored_27219 = glam_dimension_size(_H_slice_26990, 0)
        __H_slice_26990_stored_27220 = glam_dimension_size(_H_slice_26990, 1)
        _W_est_27221 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_27216 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_26991, _H_size_26992, _H_slice_26990, _W_alt_27211, _W_use_dense_27216, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c870167015ea4dfabd93f7c10a6a9ca8(__H_slice_26990_stored_27219, __H_slice_26990_stored_27220, __W_alt_27211_size_27217, __W_alt_27211_size_27218, _H_size_26991, _H_size_26992, _H_slice_26990, _W_alt_27211, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _W_est_27221, _W_use_dense_27216)
        __H_slice_26990_stored_27219 = glam_release!(__H_slice_26990_stored_27219, glam_args)
        __H_slice_26990_stored_27220 = glam_release!(__H_slice_26990_stored_27220, glam_args)
        __W_alt_27211_size_27217 = glam_release!(__W_alt_27211_size_27217, glam_args)
        __W_alt_27211_size_27218 = glam_release!(__W_alt_27211_size_27218, glam_args)
        _W_est_27221 = glam_release!(_W_est_27221, glam_args)
        if _W_use_dense_27216[]
            _W_alt_27211 = glam_release!(_W_alt_27211, glam_args)
            _W_alt_27211 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_26990, 0), finch_size(_H_slice_26990, 1), ))
            __W_alt_27211_nnz_count_27215 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_27211_nnz_count_27215_local_35711 = Finch.Scalar{0, Int64}(0)
            (_H_size_26991, _H_size_26992, _W_alt_27211, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_27211_nnz_count_27215, ) = kernel_f923e5e95abe42f38b58d717e08d43f4(_H_slice_26990, bc_update, paths, _H_size_26991, _H_size_26992, _upd_alt_27227, G, H, W, d, nS0, upd, _W_alt_27211, __W_alt_27211_nnz_count_27215, ___W_alt_27211_nnz_count_27215_local_35711, finch_size(_H_slice_26990, 0), finch_size(_H_slice_26990, 1))
            ___W_alt_27211_nnz_count_27215_local_35711 = glam_release!(___W_alt_27211_nnz_count_27215_local_35711, glam_args)
            _H_slice_26990 = glam_release!(_H_slice_26990, glam_args)
            _W_use_dense_27216 = glam_release!(_W_use_dense_27216, glam_args)
            __W_alt_27211_stored_27222 = glam_nnz(_W_alt_27211, __W_alt_27211_nnz_count_27215, 0)
            __W_alt_27211_stored_27223 = glam_nnz(_W_alt_27211, __W_alt_27211_nnz_count_27215, 1)
            __W_alt_27211_nnz_count_27215 = glam_release!(__W_alt_27211_nnz_count_27215, glam_args)
            __W_alt_27211_size_27224 = glam_size(_W_alt_27211, 0)
            __W_alt_27211_size_27225 = glam_size(_W_alt_27211, 1)
            _W_use_dense_27216 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_27226 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_26991, _H_size_26992, _W_alt_27211, _W_to_sparse_27226, _W_use_dense_27216, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4b9b249a28e74513a4ad7970d48e19e7(__W_alt_27211_stored_27222, __W_alt_27211_stored_27223, __W_alt_27211_size_27224, __W_alt_27211_size_27225, _H_size_26991, _H_size_26992, _W_alt_27211, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_27216, _W_to_sparse_27226)
            __W_alt_27211_size_27224 = glam_release!(__W_alt_27211_size_27224, glam_args)
            __W_alt_27211_size_27225 = glam_release!(__W_alt_27211_size_27225, glam_args)
            __W_alt_27211_stored_27222 = glam_release!(__W_alt_27211_stored_27222, glam_args)
            __W_alt_27211_stored_27223 = glam_release!(__W_alt_27211_stored_27223, glam_args)
            if _W_to_sparse_27226[]
                _W_to_sparse_27226 = glam_release!(_W_to_sparse_27226, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_27211, 0), finch_size(_W_alt_27211, 1), ))
                (_H_size_26991, _H_size_26992, _W_alt_27211, _W_use_dense_27216, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bca354c1f6f64840bac8a19b2f29957e(_W_alt_27211, _H_size_26991, _H_size_26992, _W_use_dense_27216, _upd_alt_27227, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_27211, 0), finch_size(_W_alt_27211, 1))
            else
                _W_to_sparse_27226 = glam_release!(_W_to_sparse_27226, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_26990, 0), finch_size(_H_slice_26990, 1), ))
            (_H_size_26991, _H_size_26992, _W_alt_27211, _W_use_dense_27216, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e7617348528e4fc5ad685d4d2cec1244(_H_slice_26990, bc_update, paths, _H_size_26991, _H_size_26992, _W_alt_27211, _W_use_dense_27216, _upd_alt_27227, G, H, d, nS0, upd, W, finch_size(_H_slice_26990, 0), finch_size(_H_slice_26990, 1))
            _H_slice_26990 = glam_release!(_H_slice_26990, glam_args)
        end
        _W_in_dense_27214 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_26991, _H_size_26992, _W_alt_27211, _W_in_dense_27214, _W_use_dense_27216, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3252893fe1244f8bb8f037db9e1c7f5d(_W_use_dense_27216, _H_size_26991, _H_size_26992, _W_alt_27211, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_27214)
        _H_slice_26993 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_26992[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_26991[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_26991[])))
        _H_size_26991 = glam_release!(_H_size_26991, glam_args)
        _H_size_26992 = glam_release!(_H_size_26992, glam_args)
        _init_arg_27006 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_27006_local_35955 = Finch.Scalar{0, Int64}(0)
        (_H_slice_26993, _W_alt_27211, _W_in_dense_27214, _W_use_dense_27216, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fd670fbf837e4aa08dc8ce14d15d634b(d, _H_slice_26993, H, _W_alt_27211, _W_in_dense_27214, _W_use_dense_27216, _upd_alt_27227, G, W, bc_update, nS0, paths, upd, _init_arg_27006, __init_arg_27006_local_35955, finch_size(H, 1), finch_size(H, 2))
        __init_arg_27006_local_35955 = glam_release!(__init_arg_27006_local_35955, glam_args)
        _init_arg_27006 = glam_release!(_init_arg_27006, glam_args)
        if _W_use_dense_27216[]
            _W_use_dense_27216 = glam_release!(_W_use_dense_27216, glam_args)
            __upd_alt_27227_size_27233 = glam_size(_upd_alt_27227, 0)
            __upd_alt_27227_size_27234 = glam_size(_upd_alt_27227, 1)
            __H_slice_26993_stored_27235 = glam_dimension_size(_H_slice_26993, 0)
            __H_slice_26993_stored_27236 = glam_dimension_size(_H_slice_26993, 1)
            _upd_est_27237 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_27232 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_26993, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_use_dense_27232, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_97de5cb960c44308a42b614ee47c826f(__H_slice_26993_stored_27235, __H_slice_26993_stored_27236, __upd_alt_27227_size_27233, __upd_alt_27227_size_27234, _H_slice_26993, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_27237, _upd_use_dense_27232)
            __H_slice_26993_stored_27235 = glam_release!(__H_slice_26993_stored_27235, glam_args)
            __H_slice_26993_stored_27236 = glam_release!(__H_slice_26993_stored_27236, glam_args)
            __upd_alt_27227_size_27233 = glam_release!(__upd_alt_27227_size_27233, glam_args)
            __upd_alt_27227_size_27234 = glam_release!(__upd_alt_27227_size_27234, glam_args)
            _upd_est_27237 = glam_release!(_upd_est_27237, glam_args)
            if _upd_use_dense_27232[]
                _upd_alt_27227 = glam_release!(_upd_alt_27227, glam_args)
                _upd_alt_27227 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_26993, 0), finch_size(_H_slice_26993, 1), ))
                __upd_alt_27227_nnz_count_27231 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_27227_nnz_count_27231_local_36063 = Finch.Scalar{0, Int64}(0)
                (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_27227_nnz_count_27231, ) = kernel_c453a9d3dc7947549f8c3535c804545c(_H_slice_26993, G, _W_alt_27211, _W_in_dense_27214, H, W, bc_update, d, nS0, paths, upd, _upd_alt_27227, __upd_alt_27227_nnz_count_27231, ___upd_alt_27227_nnz_count_27231_local_36063, finch_size(_H_slice_26993, 0), finch_size(_H_slice_26993, 1), finch_size(G, 1))
                ___upd_alt_27227_nnz_count_27231_local_36063 = glam_release!(___upd_alt_27227_nnz_count_27231_local_36063, glam_args)
                _H_slice_26993 = glam_release!(_H_slice_26993, glam_args)
                _upd_use_dense_27232 = glam_release!(_upd_use_dense_27232, glam_args)
                __upd_alt_27227_stored_27238 = glam_nnz(_upd_alt_27227, __upd_alt_27227_nnz_count_27231, 0)
                __upd_alt_27227_stored_27239 = glam_nnz(_upd_alt_27227, __upd_alt_27227_nnz_count_27231, 1)
                __upd_alt_27227_nnz_count_27231 = glam_release!(__upd_alt_27227_nnz_count_27231, glam_args)
                __upd_alt_27227_size_27240 = glam_size(_upd_alt_27227, 0)
                __upd_alt_27227_size_27241 = glam_size(_upd_alt_27227, 1)
                _upd_use_dense_27232 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_27242 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_to_sparse_27242, _upd_use_dense_27232, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ac3665e3d30f409590a4e827e035b672(__upd_alt_27227_stored_27238, __upd_alt_27227_stored_27239, __upd_alt_27227_size_27240, __upd_alt_27227_size_27241, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_27232, _upd_to_sparse_27242)
                __upd_alt_27227_size_27240 = glam_release!(__upd_alt_27227_size_27240, glam_args)
                __upd_alt_27227_size_27241 = glam_release!(__upd_alt_27227_size_27241, glam_args)
                __upd_alt_27227_stored_27238 = glam_release!(__upd_alt_27227_stored_27238, glam_args)
                __upd_alt_27227_stored_27239 = glam_release!(__upd_alt_27227_stored_27239, glam_args)
                if _upd_to_sparse_27242[]
                    _upd_to_sparse_27242 = glam_release!(_upd_to_sparse_27242, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_27227, 0), finch_size(_upd_alt_27227, 1), ))
                    (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_use_dense_27232, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9c0230dac360459d959e137bd80e5204(_upd_alt_27227, _W_alt_27211, _W_in_dense_27214, _upd_use_dense_27232, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_27227, 0), finch_size(_upd_alt_27227, 1))
                else
                    _upd_to_sparse_27242 = glam_release!(_upd_to_sparse_27242, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_26993, 0), finch_size(_H_slice_26993, 1), ))
                (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_use_dense_27232, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_85fc937e0d8d4dde9d652331f392445c(_H_slice_26993, G, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_use_dense_27232, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_26993, 0), finch_size(_H_slice_26993, 1), finch_size(G, 1))
                _H_slice_26993 = glam_release!(_H_slice_26993, glam_args)
            end
            _upd_in_dense_27230 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_in_dense_27230, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_18a1deacf8f546288415bf79e881b25e(_upd_use_dense_27232, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27230)
            _upd_use_dense_27232 = glam_release!(_upd_use_dense_27232, glam_args)
        else
            _W_use_dense_27216 = glam_release!(_W_use_dense_27216, glam_args)
            __upd_alt_27227_size_27244 = glam_size(_upd_alt_27227, 0)
            __upd_alt_27227_size_27245 = glam_size(_upd_alt_27227, 1)
            __H_slice_26993_stored_27246 = glam_dimension_size(_H_slice_26993, 0)
            __H_slice_26993_stored_27247 = glam_dimension_size(_H_slice_26993, 1)
            _upd_est_27248 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_27243 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_26993, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_use_dense_27243, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_97de5cb960c44308a42b614ee47c826f(__H_slice_26993_stored_27246, __H_slice_26993_stored_27247, __upd_alt_27227_size_27244, __upd_alt_27227_size_27245, _H_slice_26993, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_27248, _upd_use_dense_27243)
            __H_slice_26993_stored_27246 = glam_release!(__H_slice_26993_stored_27246, glam_args)
            __H_slice_26993_stored_27247 = glam_release!(__H_slice_26993_stored_27247, glam_args)
            __upd_alt_27227_size_27244 = glam_release!(__upd_alt_27227_size_27244, glam_args)
            __upd_alt_27227_size_27245 = glam_release!(__upd_alt_27227_size_27245, glam_args)
            _upd_est_27248 = glam_release!(_upd_est_27248, glam_args)
            if _upd_use_dense_27243[]
                _upd_alt_27227 = glam_release!(_upd_alt_27227, glam_args)
                _upd_alt_27227 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_26993, 0), finch_size(_H_slice_26993, 1), ))
                __upd_alt_27227_nnz_count_27231 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_27227_nnz_count_27231_local_36356 = Finch.Scalar{0, Int64}(0)
                (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_27227_nnz_count_27231, ) = kernel_57864d8cd467496e92a154140553e77c(_H_slice_26993, G, W, _W_alt_27211, _W_in_dense_27214, H, bc_update, d, nS0, paths, upd, _upd_alt_27227, __upd_alt_27227_nnz_count_27231, ___upd_alt_27227_nnz_count_27231_local_36356, finch_size(_H_slice_26993, 0), finch_size(_H_slice_26993, 1), finch_size(G, 1))
                ___upd_alt_27227_nnz_count_27231_local_36356 = glam_release!(___upd_alt_27227_nnz_count_27231_local_36356, glam_args)
                _H_slice_26993 = glam_release!(_H_slice_26993, glam_args)
                _upd_use_dense_27243 = glam_release!(_upd_use_dense_27243, glam_args)
                __upd_alt_27227_stored_27249 = glam_nnz(_upd_alt_27227, __upd_alt_27227_nnz_count_27231, 0)
                __upd_alt_27227_stored_27250 = glam_nnz(_upd_alt_27227, __upd_alt_27227_nnz_count_27231, 1)
                __upd_alt_27227_nnz_count_27231 = glam_release!(__upd_alt_27227_nnz_count_27231, glam_args)
                __upd_alt_27227_size_27251 = glam_size(_upd_alt_27227, 0)
                __upd_alt_27227_size_27252 = glam_size(_upd_alt_27227, 1)
                _upd_use_dense_27243 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_27253 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_to_sparse_27253, _upd_use_dense_27243, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ac3665e3d30f409590a4e827e035b672(__upd_alt_27227_stored_27249, __upd_alt_27227_stored_27250, __upd_alt_27227_size_27251, __upd_alt_27227_size_27252, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_27243, _upd_to_sparse_27253)
                __upd_alt_27227_size_27251 = glam_release!(__upd_alt_27227_size_27251, glam_args)
                __upd_alt_27227_size_27252 = glam_release!(__upd_alt_27227_size_27252, glam_args)
                __upd_alt_27227_stored_27249 = glam_release!(__upd_alt_27227_stored_27249, glam_args)
                __upd_alt_27227_stored_27250 = glam_release!(__upd_alt_27227_stored_27250, glam_args)
                if _upd_to_sparse_27253[]
                    _upd_to_sparse_27253 = glam_release!(_upd_to_sparse_27253, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_27227, 0), finch_size(_upd_alt_27227, 1), ))
                    (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_use_dense_27243, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9c0230dac360459d959e137bd80e5204(_upd_alt_27227, _W_alt_27211, _W_in_dense_27214, _upd_use_dense_27243, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_27227, 0), finch_size(_upd_alt_27227, 1))
                else
                    _upd_to_sparse_27253 = glam_release!(_upd_to_sparse_27253, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_26993, 0), finch_size(_H_slice_26993, 1), ))
                (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_use_dense_27243, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_483e4a0f8a0f426b8fe5b7353b752df6(_H_slice_26993, G, W, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_use_dense_27243, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_26993, 0), finch_size(_H_slice_26993, 1), finch_size(G, 1))
                _H_slice_26993 = glam_release!(_H_slice_26993, glam_args)
            end
            _upd_in_dense_27230 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_in_dense_27230, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_18a1deacf8f546288415bf79e881b25e(_upd_use_dense_27243, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27230)
            _upd_use_dense_27243 = glam_release!(_upd_use_dense_27243, glam_args)
        end
        if _upd_in_dense_27230[]
            (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_in_dense_27230, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_31bce765a6a74dc3adf9e7eea8326ce7(bc_update, _upd_alt_27227, paths, _W_alt_27211, _W_in_dense_27214, _upd_in_dense_27230, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_in_dense_27230, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1b60f7e7d4c84d12baa6c74df0b5169a(bc_update, upd, paths, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_in_dense_27230, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_27001 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_27004 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_27211, _W_in_dense_27214, _condition_27004, _upd_alt_27227, _upd_in_dense_27230, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5ca080c698864da4b181b1152f1db696(d, _W_alt_27211, _W_in_dense_27214, _upd_alt_27227, _upd_in_dense_27230, G, H, W, bc_update, nS0, paths, upd, _d_27001, _condition_27004)
    end
    _condition_27004 = glam_release!(_condition_27004, glam_args)
    _W_alt_27211 = glam_release!(_W_alt_27211, glam_args)
    _upd_alt_27227 = glam_release!(_upd_alt_27227, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_27214[]
        _W_in_dense_27214 = glam_release!(_W_in_dense_27214, glam_args)
    else
        _W_in_dense_27214 = glam_release!(_W_in_dense_27214, glam_args)
    end
    if _upd_in_dense_27230[]
        _upd_in_dense_27230 = glam_release!(_upd_in_dense_27230, glam_args)
    else
        _upd_in_dense_27230 = glam_release!(_upd_in_dense_27230, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_26999 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_36690 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_6213a5463194424fbfab64a643607317(bc_update, nS0, centrality, _centrality_26999, _nS0_local_36690, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_36690 = glam_release!(_nS0_local_36690, glam_args)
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
