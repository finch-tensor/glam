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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#25017 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#25017_local#25278 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#25017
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
    Finch.@finch_kernel function kernel_728b7f84b7db460892b07f1cbdb467c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, #G_T#24985, #G_stored#24989, #G_stored#24990, #frontier#24974, #frontier_alt#24997, #frontier_in_dense#25000, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e52215d15afd4e039a875b4cc6e269e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := false
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 2
# arguments: ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25000 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, #G_T#24985, #G_stored#24989, #G_stored#24990, #frontier#24974, #frontier_alt#24997, #frontier_in_dense#25000, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2ad286388ac44cc6b95a7f52fe2b0192(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := true
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 3
# arguments: ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25000 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #frontier#24974, #frontier_alt#24997, #frontier_in_dense#25000, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_20efdd8522884aa3898bc510f6d33cfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22[] := false
        return v0,v1,v2,v22,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25000 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_in_dense#25000, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7cc944241f1d490c9b59b42abc86519b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v0,v32,v33,v34,v35,v36
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24981 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#24981_local#25688 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0a29ef11feb1454f9648ac4b536f2919(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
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
# arguments: #unvisited_stored#25021 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25022 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25019 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25020 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#25023 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_379df927f1894a7d8440437ea7304022(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v39[] := min((v0[] * v1[]),(v2[] * v3[]))
        v40[] := (v39[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v40,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#25017 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#26009 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#26009_local#26115 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#25017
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
    Finch.@finch_kernel function kernel_9788018b2b4143c88675dcc77e42c8d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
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
# arguments: #unvisited_stored#25024 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25026 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25027 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25028 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_to_sparse#25028, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a824841fae664769999217fa43127b32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
        v39[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v40 .= false
        v40[] <<Finch.initwrite(false)>>= !(v39[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v40,v39,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_80085a2002dd433d835c6617d5741a97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_00816577e41441349bce441e7316c44f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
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
# arguments: ##unvisited_alt#25013_stored#25031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25029 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25030 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#25033 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_379df927f1894a7d8440437ea7304022

# block kernel 12
# arguments: #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#25017 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#25017_local#26639 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#25017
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
    Finch.@finch_kernel function kernel_13324c588d3d494daf5667c72ef7e97f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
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
# arguments: #unvisited_stored#25034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25036 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25037 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25038 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_to_sparse#25038, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a824841fae664769999217fa43127b32

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_80085a2002dd433d835c6617d5741a97

# block kernel 15
# arguments: #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2ef90ce5756741cfbe8d1bbd7802651d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        for v63 = 1:v36
            for v64 = 1:v37
                v0[v64,v63] &= isequal(v1[v64,v63],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v1,v0,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#25018 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, #unvisited_use_dense#25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c7dde7f96ec147958ef5543a7e8709a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36)
        v36 .= false
        v36[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v36,v0,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35
    end
end)

# block kernel 17
# arguments: #frontier_stored#24986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#24994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24996 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #push_pull_condition#24996, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7a887e7a7d72438fbcd3ca464626bda4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v40[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v41[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(v2[],v7[]),1))
        v42[] := (v40[] <= v41[])
        return v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v3,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v42,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39
    end
end)

# block kernel 18
# arguments: ##frontier_alt#24997_stored#25069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25070 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_stored#25071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25067 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25068 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_est#25075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25066 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25066, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5e5c6e642e21461eadd05413b57620cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v43,v19,v20,v21,v3,v4,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 19
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24974_alt#25061_nnz_count#25065 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#24974_alt#25061_nnz_count#25065_local#27287 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24974_alt#25061_nnz_count#25065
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
    Finch.@finch_kernel function kernel_42cdad468c164dd8bd95c815132975b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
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
# arguments: ###frontier#24974_alt#25061_stored#25076 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_stored#25077 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25078 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25079 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25066 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_to_sparse#25080 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_to_sparse#25080, ##frontier#24974_use_dense#25066, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7148d2ce517d48d5ad280d2c5926ba49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
        v40[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v41 .= false
        v41[] <<Finch.initwrite(false)>>= !(v40[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v41,v40,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39
    end
end)

# block kernel 21
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25066 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25066, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1a9b9d8bc2ef4267af1064275ff0901f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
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
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25066 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25066, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5e78c37f583b406a8a1d8e4f032ae9b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v40)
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
# arguments: ##frontier#24974_use_dense#25066 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_338b8471b10b4f0da748c0e3923643e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        v37 .= false
        v37[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v37,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36
    end
end)

# block kernel 24
# arguments: ##frontier_alt#24997_stored#25084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25085 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_size#25088 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25082 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25083 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_est#25090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25081 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25081, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_215c4d52f8c94d5b91c4b58174379c09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v2,v5,v10,v11,v12,v13,v14,v15,v16,v43,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 25
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24974_alt#25061_nnz_count#25065 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#27826 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#24974_alt#25061_nnz_count#25065_local#27933 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24974_alt#25061_nnz_count#25065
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
    Finch.@finch_kernel function kernel_bf5b3493aec74cf1ac426b84e374ce0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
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
# arguments: ###frontier#24974_alt#25061_stored#25091 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_stored#25092 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25093 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25094 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25081 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_to_sparse#25095 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_to_sparse#25095, ##frontier#24974_use_dense#25081, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7148d2ce517d48d5ad280d2c5926ba49

# block kernel 27
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25081 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25081, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1a9b9d8bc2ef4267af1064275ff0901f

# block kernel 28
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25081 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#27936 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25081, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_25bcc14ae5a04ea5bffe5a42e0bf9c27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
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
# arguments: ##frontier#24974_use_dense#25081 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_338b8471b10b4f0da748c0e3923643e8

# block kernel 30
# arguments: #frontier_stored#24986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#24994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24996 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #push_pull_condition#24996, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7a887e7a7d72438fbcd3ca464626bda4

# block kernel 31
# arguments: ##frontier_alt#24997_stored#25099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_stored#25101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25097 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25098 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_est#25105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25096 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25096, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d812db537b454bcda8b3c5bb9f86a90a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v43,v19,v20,v21,v22,v23,v3,v4,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 32
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24974_alt#25061_nnz_count#25065 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#24974_alt#25061_nnz_count#25065_local#28694 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24974_alt#25061_nnz_count#25065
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
    Finch.@finch_kernel function kernel_cb4ee6ab9c9f46029ec08e2856de1740(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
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
# arguments: ###frontier#24974_alt#25061_stored#25106 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_stored#25107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25108 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25109 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25096 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_to_sparse#25110 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_to_sparse#25110, ##frontier#24974_use_dense#25096, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7148d2ce517d48d5ad280d2c5926ba49

# block kernel 34
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25096 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25096, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1a9b9d8bc2ef4267af1064275ff0901f

# block kernel 35
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25096 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25096, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_349604e9397b415bbff7422d54090278(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v40)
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
# arguments: ##frontier#24974_use_dense#25096 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_338b8471b10b4f0da748c0e3923643e8

# block kernel 37
# arguments: ##frontier_alt#24997_stored#25114 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25115 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25117 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_size#25118 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25112 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25113 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_est#25120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25111 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25111, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_31a1220102a34afb8dd2bf5a5ebda319(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v2,v5,v12,v13,v14,v15,v16,v43,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 38
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24974_alt#25061_nnz_count#25065 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#29233 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#24974_alt#25061_nnz_count#25065_local#29340 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24974_alt#25061_nnz_count#25065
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
    Finch.@finch_kernel function kernel_014d2ea082a64259abe285bfeb373e15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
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
# arguments: ###frontier#24974_alt#25061_stored#25121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_stored#25122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25123 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25124 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25111 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_to_sparse#25125 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_to_sparse#25125, ##frontier#24974_use_dense#25111, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7148d2ce517d48d5ad280d2c5926ba49

# block kernel 40
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25111 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25111, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1a9b9d8bc2ef4267af1064275ff0901f

# block kernel 41
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25111 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#29343 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25111, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_df9b931154a8440fbe4db85a0e0dbdaa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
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
# arguments: ##frontier#24974_use_dense#25111 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_338b8471b10b4f0da748c0e3923643e8

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24981 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#24981_local#25796 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a739f293cae74aaf9b7d1e58b9ec0eb9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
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
# arguments: #unvisited_stored#25042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25043 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25040 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25041 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#25044 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_379df927f1894a7d8440437ea7304022

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#25017 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#29977 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#29977_local#30083 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#25017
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
    Finch.@finch_kernel function kernel_ed9474efd0464fd3bba548b858cc110f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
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
# arguments: #unvisited_stored#25045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25046 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25047 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25048 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25049 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_to_sparse#25049, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a824841fae664769999217fa43127b32

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_80085a2002dd433d835c6617d5741a97

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_aa3441681aaa4e9295a2f03b1356ad80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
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
# arguments: ##unvisited_alt#25013_stored#25052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25053 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25050 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25051 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#25054 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_379df927f1894a7d8440437ea7304022

# block kernel 50
# arguments: #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#25017 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#25017_local#30607 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#25017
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
    Finch.@finch_kernel function kernel_8e2d959397b74dc0b546541753cfdb69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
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
# arguments: #unvisited_stored#25055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#25057 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#25058 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#25059 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_to_sparse#25059, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a824841fae664769999217fa43127b32

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_80085a2002dd433d835c6617d5741a97

# block kernel 53
# arguments: #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_31de56a50a65445bb93418189f6f6581(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37)
        for v63 = 1:v36
            for v64 = 1:v37
                v0[v64,v63] &= isequal(v1[v64,v63],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v0,v26,v27,v28,v29,v30,v31,v1,v32,v33,v34,v35
    end
end)

# block kernel 54
# arguments: #unvisited_use_dense#25039 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, #unvisited_use_dense#25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c7dde7f96ec147958ef5543a7e8709a7

# block kernel 55
# arguments: #frontier_stored#24986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#24994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24996 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #push_pull_condition#24996, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7a887e7a7d72438fbcd3ca464626bda4

# block kernel 56
# arguments: #frontier_stored#25129 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25130 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25131 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25127 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25128 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_est#25135 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25126 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25126, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_429c5fed77d64550a321e836a05ba779(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v43,v19,v20,v21,v22,v23,v24,v25,v3,v4,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24974_alt#25061_nnz_count#25065 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#24974_alt#25061_nnz_count#25065_local#31255 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24974_alt#25061_nnz_count#25065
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
    Finch.@finch_kernel function kernel_ab0d9b9d5f5843d88986ec8d50d22c9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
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
# arguments: ###frontier#24974_alt#25061_stored#25136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_stored#25137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25138 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25139 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25126 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_to_sparse#25140 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_to_sparse#25140, ##frontier#24974_use_dense#25126, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7148d2ce517d48d5ad280d2c5926ba49

# block kernel 59
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25126 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25126, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1a9b9d8bc2ef4267af1064275ff0901f

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25126 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25126, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_afa3a8534c404ad892d63984816d5798(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v40)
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
# arguments: ##frontier#24974_use_dense#25126 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_338b8471b10b4f0da748c0e3923643e8

# block kernel 62
# arguments: #frontier_stored#25144 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25145 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#25147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25148 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25142 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25143 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_est#25150 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25141 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25141, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_80b0490bd29c4425b6359e97d203eb52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v2,v5,v14,v15,v16,v43,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24974_alt#25061_nnz_count#25065 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#31794 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#24974_alt#25061_nnz_count#25065_local#31901 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24974_alt#25061_nnz_count#25065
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
    Finch.@finch_kernel function kernel_978e2ef0c76b4f6dab0b54dc6c7ad520(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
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
# arguments: ###frontier#24974_alt#25061_stored#25151 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_stored#25152 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25153 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25154 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25141 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_to_sparse#25155 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_to_sparse#25155, ##frontier#24974_use_dense#25141, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7148d2ce517d48d5ad280d2c5926ba49

# block kernel 65
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25141 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25141, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1a9b9d8bc2ef4267af1064275ff0901f

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25141 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#31904 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25141, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ce6eb44ded27474c9e27cbb5e41708ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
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
# arguments: ##frontier#24974_use_dense#25141 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_338b8471b10b4f0da748c0e3923643e8

# block kernel 68
# arguments: #frontier_stored#24986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#24988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#24991 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#24994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#24995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#24996 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #push_pull_condition#24996, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7a887e7a7d72438fbcd3ca464626bda4

# block kernel 69
# arguments: #frontier_stored#25159 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25160 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25161 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25164 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25157 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25158 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_est#25165 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25156 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25156, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8166445dbc574c88b1e8d585dcf17e98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v43,v19,v20,v21,v22,v23,v24,v25,v26,v27,v3,v4,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24974_alt#25061_nnz_count#25065 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#24974_alt#25061_nnz_count#25065_local#32662 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24974_alt#25061_nnz_count#25065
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
    Finch.@finch_kernel function kernel_b5dac93ff7a44f5fa85aedce559f17bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v41)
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
# arguments: ###frontier#24974_alt#25061_stored#25166 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_stored#25167 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25168 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25169 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25156 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_to_sparse#25170 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_to_sparse#25170, ##frontier#24974_use_dense#25156, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7148d2ce517d48d5ad280d2c5926ba49

# block kernel 72
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25156 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25156, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1a9b9d8bc2ef4267af1064275ff0901f

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25156 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25156, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_25c979b92e6f4379bdd940f54d1403b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v40)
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
# arguments: ##frontier#24974_use_dense#25156 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_338b8471b10b4f0da748c0e3923643e8

# block kernel 75
# arguments: #frontier_stored#25174 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25175 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#25013_stored#25177 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#25178 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25172 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25173 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_est#25180 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25171 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25171, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4dccb1d29a7d4b08a27691ecf52d6825(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42,v43)
        v42[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v43[] := (v42[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v14,v15,v2,v5,v16,v43,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#24974_alt#25061_nnz_count#25065 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#33201 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#24974_alt#25061_nnz_count#25065_local#33308 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#24974_alt#25061_nnz_count#25065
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
    Finch.@finch_kernel function kernel_0646453e31e640cf91523c681c4936c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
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
# arguments: ###frontier#24974_alt#25061_stored#25181 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_stored#25182 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#24974_alt#25061_size#25183 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#24974_alt#25061_size#25184 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25171 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_to_sparse#25185 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_to_sparse#25185, ##frontier#24974_use_dense#25171, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7148d2ce517d48d5ad280d2c5926ba49

# block kernel 78
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_use_dense#25171 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25171, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_1a9b9d8bc2ef4267af1064275ff0901f

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_use_dense#25171 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#33311 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_use_dense#25171, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c8f5eb105ec14675b6973b58603f396a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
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
# arguments: ##frontier#24974_use_dense#25171 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_338b8471b10b4f0da748c0e3923643e8

# block kernel 81
# arguments: ##frontier#24974_stored#25005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_stored#25006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_size#25003 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24997_size#25004 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#25007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_dc5f0155085d4fa8b29ebe3c2384c776(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v41[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v42[] := (v41[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v42,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40
    end
end)

# block kernel 82
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#24997_nnz_count#25001 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#24997_nnz_count#25001_local#34058 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#24997_nnz_count#25001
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
    Finch.@finch_kernel function kernel_bfd10426a50e4e1289e3307228d442c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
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
# arguments: ##frontier_alt#24997_stored#25008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_stored#25009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_size#25010 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24997_size#25011 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#25012 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_to_sparse#25012, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_341fef50fe644d1ea915cc8c917647b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41,v42)
        v41[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v42 .= false
        v42[] <<Finch.initwrite(false)>>= !(v41[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v42,v41,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40
    end
end)

# block kernel 84
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f47c4d36679d48ddabc3e12a40d5c4d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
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
# arguments: ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f47c4d36679d48ddabc3e12a40d5c4d6

# block kernel 86
# arguments: ##frontier#24974_stored#25005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_stored#25006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_size#25003 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24997_size#25004 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#25007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_dc5f0155085d4fa8b29ebe3c2384c776

# block kernel 87
# arguments: #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#24997_nnz_count#25001 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#24997_nnz_count#25001_local#34602 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#24997_nnz_count#25001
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
    Finch.@finch_kernel function kernel_16e8b45184454ae5be96970fc3de0bd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40)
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
# arguments: ##frontier_alt#24997_stored#25008 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_stored#25009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#24997_size#25010 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#24997_size#25011 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#25012 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_to_sparse#25012, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_341fef50fe644d1ea915cc8c917647b5

# block kernel 89
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_34b0b730bb5a4895964908e39dcad624(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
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
# arguments: #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_04dd7017314e43a08f3feaf4c920f33e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39)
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
# arguments: #frontier_use_dense#25002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_in_dense#25000, #frontier_use_dense#25002, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f7442846eb904873aa09181b1dffccbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38)
        v38 .= false
        v38[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v38,v0,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37
    end
end)

# block kernel 92
# arguments: #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25000 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35035 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_in_dense#25000, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_418282841ebe4165a4a50c374128bdad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#24985_stored#24992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#24993 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25116 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25176 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#24985_stored#25179 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#24974_alt#25061 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#24985 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#24989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#24990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25072 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25103 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25132 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25133 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25162 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#25163 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#24974 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#24997 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#25000 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#25013 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35145 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#24985_stored#24992, ##G_T#24985_stored#24993, ##G_T#24985_stored#25086, ##G_T#24985_stored#25089, ##G_T#24985_stored#25116, ##G_T#24985_stored#25119, ##G_T#24985_stored#25146, ##G_T#24985_stored#25149, ##G_T#24985_stored#25176, ##G_T#24985_stored#25179, ##frontier#24974_alt#25061, ##frontier#24974_in_dense#25064, #G_T#24985, #G_stored#24989, #G_stored#24990, #G_stored#25072, #G_stored#25073, #G_stored#25102, #G_stored#25103, #G_stored#25132, #G_stored#25133, #G_stored#25162, #G_stored#25163, #frontier#24974, #frontier_alt#24997, #frontier_in_dense#25000, #unvisited_alt#25013, #unvisited_in_dense#25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_891db6d442264bccac59ee28ff730903(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35,v36,v37,v38,v39,v40,v41)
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
# arguments: #unvisited_in_dense#25016 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#24974_in_dense#25064 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#25060 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#24974_in_dense#25064, #unvisited_in_alt#25060, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_05c23ac960bf476988ad1d06bd348aa6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#24982 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#24982, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3c0b161e3de142839007e8d79404a60f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#24982 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25186, #W_in_dense#25189, #condition#24982, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0aba5db60bf8413badbcb1ea7a59f855(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 97
# arguments: #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#24982 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25186, #W_in_dense#25189, #condition#24982, #upd_alt#25202, #upd_in_dense#25205, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e45e712aee9c4eb8b4d9086b1fd808bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#24969 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24970 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24983 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#24983_local#35345 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#24969, #H_size#24970, #H_slice#24968, #W_alt#25186, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9fda4140849844378d4ba7940a7d7bb2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#24968_stored#25194 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24968_stored#25195 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#25186_size#25192 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#25186_size#25193 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24969 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24970 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#25196 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#25191 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24969, #H_size#24970, #H_slice#24968, #W_alt#25186, #W_use_dense#25191, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_bdf1d23935f246eb9195a6006eace93a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: #H_slice#24968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24969 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24970 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#25186_nnz_count#25190 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#25186_nnz_count#25190_local#35454 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#24969, #H_size#24970, #W_alt#25186, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#25186_nnz_count#25190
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
    Finch.@finch_kernel function kernel_03dc5f73e3ad4b41bdfa47c054be8c49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#25186_stored#25197 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#25186_stored#25198 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#25186_size#25199 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#25186_size#25200 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24969 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24970 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#25191 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#25201 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24969, #H_size#24970, #W_alt#25186, #W_to_sparse#25201, #W_use_dense#25191, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_933fd71ba825499bae80d6e743c87c08(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 102
# arguments: #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24969 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24970 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#25191 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#24969, #H_size#24970, #W_alt#25186, #W_use_dense#25191, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_aec26206ac35422c925559005434203e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#24968 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#24969 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24970 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#25191 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#24969, #H_size#24970, #W_alt#25186, #W_use_dense#25191, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_369e20b62da049d5b885798ef7624456(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#25191 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#24969 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#24970 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#24969, #H_size#24970, #W_alt#25186, #W_in_dense#25189, #W_use_dense#25191, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_64e359a316ae467e919b962723329c5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24971 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#25191 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#24984 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#24984_local#35698 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#24971, #W_alt#25186, #W_in_dense#25189, #W_use_dense#25191, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_198c47945f6848c9985538ae9e749178(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#24971_stored#25210 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24971_stored#25211 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25202_size#25208 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#25202_size#25209 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24971 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#25212 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#25207 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24971, #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_use_dense#25207, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_eb74757166f84b358c97fffb453167d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 107
# arguments: #H_slice#24971 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#25202_nnz_count#25206 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#25202_nnz_count#25206_local#35806 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#25202_nnz_count#25206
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
    Finch.@finch_kernel function kernel_68a98bbd7e4d461ebcfca8ad69aa47e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#25202_stored#25213 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25202_stored#25214 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25202_size#25215 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#25202_size#25216 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#25207 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#25217 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_to_sparse#25217, #upd_use_dense#25207, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c2faab9eaf074a57b3ccb365d04c9971(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 109
# arguments: #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#25207 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_use_dense#25207, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_d0b11a1fcf2f4af7a8988e5372dc3a5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#24971 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#25207 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_use_dense#25207, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_324d911cae2244848fba21b486dec6cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#25207 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_in_dense#25205, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_daeb0228cdb84fc48a58b1b71cb05189(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 112
# arguments: ##H_slice#24971_stored#25221 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#24971_stored#25222 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25202_size#25219 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#25202_size#25220 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#24971 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#25223 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#25218 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#24971, #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_use_dense#25218, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_eb74757166f84b358c97fffb453167d3

# block kernel 113
# arguments: #H_slice#24971 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#25202_nnz_count#25206 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#25202_nnz_count#25206_local#36099 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#25202_nnz_count#25206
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
    Finch.@finch_kernel function kernel_0ebb19bad0eb436bb732997bc3425182(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#25202_stored#25224 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25202_stored#25225 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#25202_size#25226 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#25202_size#25227 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#25218 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#25228 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_to_sparse#25228, #upd_use_dense#25218, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_c2faab9eaf074a57b3ccb365d04c9971

# block kernel 115
# arguments: #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#25218 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_use_dense#25218, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_d0b11a1fcf2f4af7a8988e5372dc3a5b

# block kernel 116
# arguments: #H_slice#24971 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#25218 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_use_dense#25218, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f921b304e07847c7be03235689c816b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#25218 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25205 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_in_dense#25205, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_daeb0228cdb84fc48a58b1b71cb05189

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#25205 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_in_dense#25205, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a22cbee4370544e9bf383fa0e314296c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25205 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#25186, #W_in_dense#25189, #upd_alt#25202, #upd_in_dense#25205, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c9e26a0563d548ed9893ed2fb30da450(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#25186 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#25189 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#25202 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#25205 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#24979 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#24982 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#25186, #W_in_dense#25189, #condition#24982, #upd_alt#25202, #upd_in_dense#25205, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_51224bfe55cc4ebf876e1de426f18146(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#24977 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#36433 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_f78a79c54982404abcd9f056c33900a0(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_25017, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_25017_local_25278, _init_arg_24975, _init_arg_24976, _frontier_24974, _G_T_24985, _G_stored_24989, _G_stored_24990, __G_T_24985_stored_24992, __G_T_24985_stored_24993, _init_arg_24998, _init_arg_24999, _frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, _frontier_in_dense_25000, _init_arg_25014, _init_arg_25015, _unvisited_alt_25013, _unvisited_in_dense_25016, _init_arg_25062, _init_arg_25063, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, __frontier_24974_in_dense_25064, _G_stored_25072, _G_stored_25073, __G_T_24985_stored_25086, __G_T_24985_stored_25089, _G_stored_25102, _G_stored_25103, __G_T_24985_stored_25116, __G_T_24985_stored_25119, _G_stored_25132, _G_stored_25133, __G_T_24985_stored_25146, __G_T_24985_stored_25149, _G_stored_25162, _G_stored_25163, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _init_arg_24981, __init_arg_24981_local_25688, _unvisited_size_25019, _unvisited_size_25020, _unvisited_stored_25021, _unvisited_stored_25022, _unvisited_est_25023, _unvisited_use_dense_25018, _unvisited_nnz_delta_26009, __unvisited_nnz_delta_26009_local_26115, _unvisited_stored_25024, _unvisited_stored_25025, _unvisited_size_25026, _unvisited_size_25027, _unvisited_to_sparse_25028, _unvisited_size_25029, _unvisited_size_25030, __unvisited_alt_25013_stored_25031, __unvisited_alt_25013_stored_25032, _unvisited_est_25033, __unvisited_nnz_count_25017_local_26639, _unvisited_stored_25034, _unvisited_stored_25035, _unvisited_size_25036, _unvisited_size_25037, _unvisited_to_sparse_25038, _frontier_stored_24986, _unvisited_stored_24987, _frontier_stored_24988, _unvisited_stored_24991, _push_pull_cost_24994, _push_pull_cost_24995, _push_pull_condition_24996, ___frontier_24974_alt_25061_size_25067, ___frontier_24974_alt_25061_size_25068, __frontier_alt_24997_stored_25069, _unvisited_stored_25070, __frontier_alt_24997_stored_25071, _unvisited_stored_25074, __frontier_24974_est_25075, __frontier_24974_use_dense_25066, ____frontier_24974_alt_25061_nnz_count_25065_local_27287, ___frontier_24974_alt_25061_stored_25076, ___frontier_24974_alt_25061_stored_25077, ___frontier_24974_alt_25061_size_25078, ___frontier_24974_alt_25061_size_25079, __frontier_24974_to_sparse_25080, ___frontier_24974_alt_25061_size_25082, ___frontier_24974_alt_25061_size_25083, __frontier_alt_24997_stored_25084, _unvisited_stored_25085, _unvisited_stored_25087, __frontier_alt_24997_size_25088, __frontier_24974_est_25090, __frontier_24974_use_dense_25081, _short_circuit_27826, ____frontier_24974_alt_25061_nnz_count_25065_local_27933, ___frontier_24974_alt_25061_stored_25091, ___frontier_24974_alt_25061_stored_25092, ___frontier_24974_alt_25061_size_25093, ___frontier_24974_alt_25061_size_25094, __frontier_24974_to_sparse_25095, _short_circuit_27936, ___frontier_24974_alt_25061_size_25097, ___frontier_24974_alt_25061_size_25098, __frontier_alt_24997_stored_25099, __unvisited_alt_25013_stored_25100, __frontier_alt_24997_stored_25101, __unvisited_alt_25013_stored_25104, __frontier_24974_est_25105, __frontier_24974_use_dense_25096, ____frontier_24974_alt_25061_nnz_count_25065_local_28694, ___frontier_24974_alt_25061_stored_25106, ___frontier_24974_alt_25061_stored_25107, ___frontier_24974_alt_25061_size_25108, ___frontier_24974_alt_25061_size_25109, __frontier_24974_to_sparse_25110, ___frontier_24974_alt_25061_size_25112, ___frontier_24974_alt_25061_size_25113, __frontier_alt_24997_stored_25114, __unvisited_alt_25013_stored_25115, __unvisited_alt_25013_stored_25117, __frontier_alt_24997_size_25118, __frontier_24974_est_25120, __frontier_24974_use_dense_25111, _short_circuit_29233, ____frontier_24974_alt_25061_nnz_count_25065_local_29340, ___frontier_24974_alt_25061_stored_25121, ___frontier_24974_alt_25061_stored_25122, ___frontier_24974_alt_25061_size_25123, ___frontier_24974_alt_25061_size_25124, __frontier_24974_to_sparse_25125, _short_circuit_29343, __init_arg_24981_local_25796, _unvisited_size_25040, _unvisited_size_25041, _unvisited_stored_25042, _unvisited_stored_25043, _unvisited_est_25044, _unvisited_use_dense_25039, _unvisited_nnz_delta_29977, __unvisited_nnz_delta_29977_local_30083, _unvisited_stored_25045, _unvisited_stored_25046, _unvisited_size_25047, _unvisited_size_25048, _unvisited_to_sparse_25049, _unvisited_size_25050, _unvisited_size_25051, __unvisited_alt_25013_stored_25052, __unvisited_alt_25013_stored_25053, _unvisited_est_25054, __unvisited_nnz_count_25017_local_30607, _unvisited_stored_25055, _unvisited_stored_25056, _unvisited_size_25057, _unvisited_size_25058, _unvisited_to_sparse_25059, ___frontier_24974_alt_25061_size_25127, ___frontier_24974_alt_25061_size_25128, _frontier_stored_25129, _unvisited_stored_25130, _frontier_stored_25131, _unvisited_stored_25134, __frontier_24974_est_25135, __frontier_24974_use_dense_25126, ____frontier_24974_alt_25061_nnz_count_25065_local_31255, ___frontier_24974_alt_25061_stored_25136, ___frontier_24974_alt_25061_stored_25137, ___frontier_24974_alt_25061_size_25138, ___frontier_24974_alt_25061_size_25139, __frontier_24974_to_sparse_25140, ___frontier_24974_alt_25061_size_25142, ___frontier_24974_alt_25061_size_25143, _frontier_stored_25144, _unvisited_stored_25145, _unvisited_stored_25147, _frontier_stored_25148, __frontier_24974_est_25150, __frontier_24974_use_dense_25141, _short_circuit_31794, ____frontier_24974_alt_25061_nnz_count_25065_local_31901, ___frontier_24974_alt_25061_stored_25151, ___frontier_24974_alt_25061_stored_25152, ___frontier_24974_alt_25061_size_25153, ___frontier_24974_alt_25061_size_25154, __frontier_24974_to_sparse_25155, _short_circuit_31904, ___frontier_24974_alt_25061_size_25157, ___frontier_24974_alt_25061_size_25158, _frontier_stored_25159, __unvisited_alt_25013_stored_25160, _frontier_stored_25161, __unvisited_alt_25013_stored_25164, __frontier_24974_est_25165, __frontier_24974_use_dense_25156, ____frontier_24974_alt_25061_nnz_count_25065_local_32662, ___frontier_24974_alt_25061_stored_25166, ___frontier_24974_alt_25061_stored_25167, ___frontier_24974_alt_25061_size_25168, ___frontier_24974_alt_25061_size_25169, __frontier_24974_to_sparse_25170, ___frontier_24974_alt_25061_size_25172, ___frontier_24974_alt_25061_size_25173, _frontier_stored_25174, __unvisited_alt_25013_stored_25175, __unvisited_alt_25013_stored_25177, _frontier_stored_25178, __frontier_24974_est_25180, __frontier_24974_use_dense_25171, _short_circuit_33201, ____frontier_24974_alt_25061_nnz_count_25065_local_33308, ___frontier_24974_alt_25061_stored_25181, ___frontier_24974_alt_25061_stored_25182, ___frontier_24974_alt_25061_size_25183, ___frontier_24974_alt_25061_size_25184, __frontier_24974_to_sparse_25185, _short_circuit_33311, __frontier_alt_24997_size_25003, __frontier_alt_24997_size_25004, __frontier_24974_stored_25005, __frontier_24974_stored_25006, _frontier_est_25007, _frontier_use_dense_25002, ___frontier_alt_24997_nnz_count_25001_local_34058, __frontier_alt_24997_stored_25008, __frontier_alt_24997_stored_25009, __frontier_alt_24997_size_25010, __frontier_alt_24997_size_25011, _frontier_to_sparse_25012, ___frontier_alt_24997_nnz_count_25001_local_34602, _nonempty_local_35035, _nonempty_local_35145, _unvisited_in_alt_25060, _condition_24982, _init_arg_25187, _init_arg_25188, _W_alt_25186, __W_alt_25186_nnz_count_25190, _W_in_dense_25189, _init_arg_25203, _init_arg_25204, _upd_alt_25202, __upd_alt_25202_nnz_count_25206, _upd_in_dense_25205, _H_size_24969, _H_size_24970, _H_slice_24968, _init_arg_24983, __init_arg_24983_local_35345, __W_alt_25186_size_25192, __W_alt_25186_size_25193, __H_slice_24968_stored_25194, __H_slice_24968_stored_25195, _W_est_25196, _W_use_dense_25191, ___W_alt_25186_nnz_count_25190_local_35454, __W_alt_25186_stored_25197, __W_alt_25186_stored_25198, __W_alt_25186_size_25199, __W_alt_25186_size_25200, _W_to_sparse_25201, _H_slice_24971, _init_arg_24984, __init_arg_24984_local_35698, __upd_alt_25202_size_25208, __upd_alt_25202_size_25209, __H_slice_24971_stored_25210, __H_slice_24971_stored_25211, _upd_est_25212, _upd_use_dense_25207, ___upd_alt_25202_nnz_count_25206_local_35806, __upd_alt_25202_stored_25213, __upd_alt_25202_stored_25214, __upd_alt_25202_size_25215, __upd_alt_25202_size_25216, _upd_to_sparse_25217, __upd_alt_25202_size_25219, __upd_alt_25202_size_25220, __H_slice_24971_stored_25221, __H_slice_24971_stored_25222, _upd_est_25223, _upd_use_dense_25218, ___upd_alt_25202_nnz_count_25206_local_36099, __upd_alt_25202_stored_25224, __upd_alt_25202_stored_25225, __upd_alt_25202_size_25226, __upd_alt_25202_size_25227, _upd_to_sparse_25228, _d_24979, centrality, _centrality_24977, _nS0_local_36433
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_25017 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_25017 = glam_release!(_unvisited_nnz_count_25017, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_25017 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_25017_local_25278 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_25017, ) = kernel_728b7f84b7db460892b07f1cbdb467c5(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_25017, __unvisited_nnz_count_25017_local_25278, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_25017_local_25278 = glam_release!(__unvisited_nnz_count_25017_local_25278, glam_args)
    _init_arg_24975 = glam_size(frontier, 0)
    _init_arg_24976 = glam_size(frontier, 1)
    _frontier_24974 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24975[]) * Int(_init_arg_24976[]))), Int(_init_arg_24976[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_24975[]) + 1)), zeros(Bool, Int(_init_arg_24975[]) * Int(_init_arg_24976[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_24975[])))
    _init_arg_24975 = glam_release!(_init_arg_24975, glam_args)
    _init_arg_24976 = glam_release!(_init_arg_24976, glam_args)
    _G_T_24985 = glam_transpose(G, (1, 0,))
    _G_stored_24989 = glam_dimension_size(G, 0)
    _G_stored_24990 = glam_dimension_size(G, 1)
    __G_T_24985_stored_24992 = glam_dimension_size(_G_T_24985, 0)
    __G_T_24985_stored_24993 = glam_dimension_size(_G_T_24985, 1)
    _init_arg_24998 = glam_size(frontier, 0)
    _init_arg_24999 = glam_size(frontier, 1)
    _frontier_alt_24997 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_24998[]) * Int(_init_arg_24999[]))), Int(_init_arg_24999[])), Int(_init_arg_24998[])))
    _init_arg_24998 = glam_release!(_init_arg_24998, glam_args)
    _init_arg_24999 = glam_release!(_init_arg_24999, glam_args)
    __frontier_alt_24997_nnz_count_25001 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_25000 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, _G_T_24985, _G_stored_24989, _G_stored_24990, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_e52215d15afd4e039a875b4cc6e269e2(__G_T_24985_stored_24992, __G_T_24985_stored_24993, _G_T_24985, _G_stored_24989, _G_stored_24990, _frontier_24974, _frontier_alt_24997, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_25000)
    _init_arg_25014 = glam_size(unvisited, 0)
    _init_arg_25015 = glam_size(unvisited, 1)
    _unvisited_alt_25013 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_25014[]) * Int(_init_arg_25015[]))), Int(_init_arg_25015[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_25014[]) + 1)), zeros(Bool, Int(_init_arg_25014[]) * Int(_init_arg_25015[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_25014[])))
    _init_arg_25014 = glam_release!(_init_arg_25014, glam_args)
    _init_arg_25015 = glam_release!(_init_arg_25015, glam_args)
    _unvisited_in_dense_25016 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, _G_T_24985, _G_stored_24989, _G_stored_24990, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_2ad286388ac44cc6b95a7f52fe2b0192(__G_T_24985_stored_24992, __G_T_24985_stored_24993, _G_T_24985, _G_stored_24989, _G_stored_24990, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_25016)
    _init_arg_25062 = glam_size(_frontier_24974, 0)
    _init_arg_25063 = glam_size(_frontier_24974, 1)
    __frontier_24974_alt_25061 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25062[]) * Int(_init_arg_25063[]))), Int(_init_arg_25063[])), Int(_init_arg_25062[])))
    _init_arg_25062 = glam_release!(_init_arg_25062, glam_args)
    _init_arg_25063 = glam_release!(_init_arg_25063, glam_args)
    ___frontier_24974_alt_25061_nnz_count_25065 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_20efdd8522884aa3898bc510f6d33cfc(__G_T_24985_stored_24992, __G_T_24985_stored_24993, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_24974_in_dense_25064)
    _G_stored_25072 = glam_dimension_size(G, 0)
    _G_stored_25073 = glam_dimension_size(G, 1)
    __G_T_24985_stored_25086 = glam_dimension_size(_G_T_24985, 0)
    __G_T_24985_stored_25089 = glam_dimension_size(_G_T_24985, 1)
    _G_stored_25102 = glam_dimension_size(G, 0)
    _G_stored_25103 = glam_dimension_size(G, 1)
    __G_T_24985_stored_25116 = glam_dimension_size(_G_T_24985, 0)
    __G_T_24985_stored_25119 = glam_dimension_size(_G_T_24985, 1)
    _G_stored_25132 = glam_dimension_size(G, 0)
    _G_stored_25133 = glam_dimension_size(G, 1)
    __G_T_24985_stored_25146 = glam_dimension_size(_G_T_24985, 0)
    __G_T_24985_stored_25149 = glam_dimension_size(_G_T_24985, 1)
    _G_stored_25162 = glam_dimension_size(G, 0)
    _G_stored_25163 = glam_dimension_size(G, 1)
    __G_T_24985_stored_25176 = glam_dimension_size(_G_T_24985, 0)
    __G_T_24985_stored_25179 = glam_dimension_size(_G_T_24985, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7cc944241f1d490c9b59b42abc86519b(d, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_24974_in_dense_25064 = glam_release!(__frontier_24974_in_dense_25064, glam_args)
        if _frontier_in_dense_25000[]
            _frontier_in_dense_25000 = glam_release!(_frontier_in_dense_25000, glam_args)
            _init_arg_24981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_24981_local_25688 = Finch.Scalar{0, Int64}(0)
            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0a29ef11feb1454f9648ac4b536f2919(paths, _frontier_alt_24997, d, H, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_alt_25013, _unvisited_in_dense_25016, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_24981, __init_arg_24981_local_25688, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_24981_local_25688 = glam_release!(__init_arg_24981_local_25688, glam_args)
            _init_arg_24981 = glam_release!(_init_arg_24981, glam_args)
            if _unvisited_in_dense_25016[]
                _unvisited_in_dense_25016 = glam_release!(_unvisited_in_dense_25016, glam_args)
                _unvisited_size_25019 = glam_size(unvisited, 0)
                _unvisited_size_25020 = glam_size(unvisited, 1)
                _unvisited_stored_25021 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                _unvisited_stored_25022 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                _unvisited_est_25023 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_25018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_379df927f1894a7d8440437ea7304022(_unvisited_stored_25021, _unvisited_stored_25022, _unvisited_size_25019, _unvisited_size_25020, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_25023, _unvisited_use_dense_25018)
                _unvisited_est_25023 = glam_release!(_unvisited_est_25023, glam_args)
                _unvisited_size_25019 = glam_release!(_unvisited_size_25019, glam_args)
                _unvisited_size_25020 = glam_release!(_unvisited_size_25020, glam_args)
                _unvisited_stored_25021 = glam_release!(_unvisited_stored_25021, glam_args)
                _unvisited_stored_25022 = glam_release!(_unvisited_stored_25022, glam_args)
                if _unvisited_use_dense_25018[]
                    _unvisited_nnz_delta_26009 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_26009_local_26115 = Finch.Scalar{0, Int64}(0)
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_25017, ) = kernel_9788018b2b4143c88675dcc77e42c8d3(unvisited, _frontier_alt_24997, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_25017, _unvisited_nnz_delta_26009, __unvisited_nnz_delta_26009_local_26115, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_26009_local_26115 = glam_release!(__unvisited_nnz_delta_26009_local_26115, glam_args)
                    _unvisited_nnz_delta_26009 = glam_release!(_unvisited_nnz_delta_26009, glam_args)
                    _unvisited_use_dense_25018 = glam_release!(_unvisited_use_dense_25018, glam_args)
                    _unvisited_stored_25024 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                    _unvisited_stored_25025 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                    _unvisited_size_25026 = glam_size(unvisited, 0)
                    _unvisited_size_25027 = glam_size(unvisited, 1)
                    _unvisited_use_dense_25018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_25028 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_to_sparse_25028, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a824841fae664769999217fa43127b32(_unvisited_stored_25024, _unvisited_stored_25025, _unvisited_size_25026, _unvisited_size_25027, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_25018, _unvisited_to_sparse_25028)
                    _unvisited_size_25026 = glam_release!(_unvisited_size_25026, glam_args)
                    _unvisited_size_25027 = glam_release!(_unvisited_size_25027, glam_args)
                    _unvisited_stored_25024 = glam_release!(_unvisited_stored_25024, glam_args)
                    _unvisited_stored_25025 = glam_release!(_unvisited_stored_25025, glam_args)
                    if _unvisited_to_sparse_25028[]
                        _unvisited_to_sparse_25028 = glam_release!(_unvisited_to_sparse_25028, glam_args)
                        _unvisited_alt_25013 = glam_release!(_unvisited_alt_25013, glam_args)
                        _unvisited_alt_25013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_80085a2002dd433d835c6617d5741a97(unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25013, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_25028 = glam_release!(_unvisited_to_sparse_25028, glam_args)
                    end
                else
                    _unvisited_alt_25013 = glam_release!(_unvisited_alt_25013, glam_args)
                    _unvisited_alt_25013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_00816577e41441349bce441e7316c44f(unvisited, _frontier_alt_24997, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25013, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_25016 = glam_release!(_unvisited_in_dense_25016, glam_args)
                _unvisited_size_25029 = glam_size(unvisited, 0)
                _unvisited_size_25030 = glam_size(unvisited, 1)
                __unvisited_alt_25013_stored_25031 = glam_dimension_size(_unvisited_alt_25013, 0)
                __unvisited_alt_25013_stored_25032 = glam_dimension_size(_unvisited_alt_25013, 1)
                _unvisited_est_25033 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_25018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_379df927f1894a7d8440437ea7304022(__unvisited_alt_25013_stored_25031, __unvisited_alt_25013_stored_25032, _unvisited_size_25029, _unvisited_size_25030, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_25033, _unvisited_use_dense_25018)
                __unvisited_alt_25013_stored_25031 = glam_release!(__unvisited_alt_25013_stored_25031, glam_args)
                __unvisited_alt_25013_stored_25032 = glam_release!(__unvisited_alt_25013_stored_25032, glam_args)
                _unvisited_est_25033 = glam_release!(_unvisited_est_25033, glam_args)
                _unvisited_size_25029 = glam_release!(_unvisited_size_25029, glam_args)
                _unvisited_size_25030 = glam_release!(_unvisited_size_25030, glam_args)
                if _unvisited_use_dense_25018[]
                    _unvisited_nnz_count_25017 = glam_release!(_unvisited_nnz_count_25017, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_25013, 0), finch_size(_unvisited_alt_25013, 1), ))
                    _unvisited_nnz_count_25017 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_25017_local_26639 = Finch.Scalar{0, Int64}(0)
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_25017, ) = kernel_13324c588d3d494daf5667c72ef7e97f(_unvisited_alt_25013, _frontier_alt_24997, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_25017, __unvisited_nnz_count_25017_local_26639, finch_size(_unvisited_alt_25013, 0), finch_size(_unvisited_alt_25013, 1))
                    __unvisited_nnz_count_25017_local_26639 = glam_release!(__unvisited_nnz_count_25017_local_26639, glam_args)
                    _unvisited_use_dense_25018 = glam_release!(_unvisited_use_dense_25018, glam_args)
                    _unvisited_stored_25034 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                    _unvisited_stored_25035 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                    _unvisited_size_25036 = glam_size(unvisited, 0)
                    _unvisited_size_25037 = glam_size(unvisited, 1)
                    _unvisited_use_dense_25018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_25038 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_to_sparse_25038, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a824841fae664769999217fa43127b32(_unvisited_stored_25034, _unvisited_stored_25035, _unvisited_size_25036, _unvisited_size_25037, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_25018, _unvisited_to_sparse_25038)
                    _unvisited_size_25036 = glam_release!(_unvisited_size_25036, glam_args)
                    _unvisited_size_25037 = glam_release!(_unvisited_size_25037, glam_args)
                    _unvisited_stored_25034 = glam_release!(_unvisited_stored_25034, glam_args)
                    _unvisited_stored_25035 = glam_release!(_unvisited_stored_25035, glam_args)
                    if _unvisited_to_sparse_25038[]
                        _unvisited_to_sparse_25038 = glam_release!(_unvisited_to_sparse_25038, glam_args)
                        _unvisited_alt_25013 = glam_release!(_unvisited_alt_25013, glam_args)
                        _unvisited_alt_25013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_80085a2002dd433d835c6617d5741a97(unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25013, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_25038 = glam_release!(_unvisited_to_sparse_25038, glam_args)
                    end
                else
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ef90ce5756741cfbe8d1bbd7802651d(_unvisited_alt_25013, _frontier_alt_24997, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_25013, 0), finch_size(_unvisited_alt_25013, 1))
                end
            end
            _unvisited_in_dense_25016 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, _unvisited_use_dense_25018, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c7dde7f96ec147958ef5543a7e8709a7(_unvisited_use_dense_25018, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_25016)
            _frontier_stored_24986 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 0)
            if _unvisited_use_dense_25018[]
                _unvisited_use_dense_25018 = glam_release!(_unvisited_use_dense_25018, glam_args)
                _unvisited_stored_24987 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                _frontier_stored_24988 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 1)
                _unvisited_stored_24991 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                _push_pull_cost_24994 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_24995 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_24996 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _push_pull_condition_24996, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7a887e7a7d72438fbcd3ca464626bda4(_frontier_stored_24986, _unvisited_stored_24987, _frontier_stored_24988, _G_stored_24989, _G_stored_24990, _unvisited_stored_24991, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_24994, _push_pull_cost_24995, _push_pull_condition_24996)
                _frontier_stored_24986 = glam_release!(_frontier_stored_24986, glam_args)
                _frontier_stored_24988 = glam_release!(_frontier_stored_24988, glam_args)
                _push_pull_cost_24994 = glam_release!(_push_pull_cost_24994, glam_args)
                _push_pull_cost_24995 = glam_release!(_push_pull_cost_24995, glam_args)
                _unvisited_stored_24987 = glam_release!(_unvisited_stored_24987, glam_args)
                _unvisited_stored_24991 = glam_release!(_unvisited_stored_24991, glam_args)
                if _push_pull_condition_24996[]
                    _push_pull_condition_24996 = glam_release!(_push_pull_condition_24996, glam_args)
                    ___frontier_24974_alt_25061_size_25067 = glam_size(__frontier_24974_alt_25061, 0)
                    ___frontier_24974_alt_25061_size_25068 = glam_size(__frontier_24974_alt_25061, 1)
                    __frontier_alt_24997_stored_25069 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 0)
                    _unvisited_stored_25070 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                    __frontier_alt_24997_stored_25071 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 1)
                    _unvisited_stored_25074 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                    __frontier_24974_est_25075 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24974_use_dense_25066 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25066, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5e5c6e642e21461eadd05413b57620cd(__frontier_alt_24997_stored_25069, _unvisited_stored_25070, __frontier_alt_24997_stored_25071, _G_stored_25072, _G_stored_25073, _unvisited_stored_25074, ___frontier_24974_alt_25061_size_25067, ___frontier_24974_alt_25061_size_25068, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_est_25075, __frontier_24974_use_dense_25066)
                    ___frontier_24974_alt_25061_size_25067 = glam_release!(___frontier_24974_alt_25061_size_25067, glam_args)
                    ___frontier_24974_alt_25061_size_25068 = glam_release!(___frontier_24974_alt_25061_size_25068, glam_args)
                    __frontier_24974_est_25075 = glam_release!(__frontier_24974_est_25075, glam_args)
                    __frontier_alt_24997_stored_25069 = glam_release!(__frontier_alt_24997_stored_25069, glam_args)
                    __frontier_alt_24997_stored_25071 = glam_release!(__frontier_alt_24997_stored_25071, glam_args)
                    _unvisited_stored_25070 = glam_release!(_unvisited_stored_25070, glam_args)
                    _unvisited_stored_25074 = glam_release!(_unvisited_stored_25074, glam_args)
                    if __frontier_24974_use_dense_25066[]
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
                        __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
                        __frontier_24974_alt_25061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24997, 0), finch_size(G, 1), ))
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_24974_alt_25061_nnz_count_25065_local_27287 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24974_alt_25061_nnz_count_25065, ) = kernel_42cdad468c164dd8bd95c815132975b0(_frontier_alt_24997, G, unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_alt_25013, _unvisited_in_dense_25016, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, ____frontier_24974_alt_25061_nnz_count_25065_local_27287, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), finch_size(G, 1))
                        ____frontier_24974_alt_25061_nnz_count_25065_local_27287 = glam_release!(____frontier_24974_alt_25061_nnz_count_25065_local_27287, glam_args)
                        __frontier_24974_use_dense_25066 = glam_release!(__frontier_24974_use_dense_25066, glam_args)
                        ___frontier_24974_alt_25061_stored_25076 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
                        ___frontier_24974_alt_25061_stored_25077 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
                        ___frontier_24974_alt_25061_size_25078 = glam_size(__frontier_24974_alt_25061, 0)
                        ___frontier_24974_alt_25061_size_25079 = glam_size(__frontier_24974_alt_25061, 1)
                        __frontier_24974_use_dense_25066 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24974_to_sparse_25080 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_to_sparse_25080, __frontier_24974_use_dense_25066, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7148d2ce517d48d5ad280d2c5926ba49(___frontier_24974_alt_25061_stored_25076, ___frontier_24974_alt_25061_stored_25077, ___frontier_24974_alt_25061_size_25078, ___frontier_24974_alt_25061_size_25079, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_use_dense_25066, __frontier_24974_to_sparse_25080)
                        ___frontier_24974_alt_25061_size_25078 = glam_release!(___frontier_24974_alt_25061_size_25078, glam_args)
                        ___frontier_24974_alt_25061_size_25079 = glam_release!(___frontier_24974_alt_25061_size_25079, glam_args)
                        ___frontier_24974_alt_25061_stored_25076 = glam_release!(___frontier_24974_alt_25061_stored_25076, glam_args)
                        ___frontier_24974_alt_25061_stored_25077 = glam_release!(___frontier_24974_alt_25061_stored_25077, glam_args)
                        if __frontier_24974_to_sparse_25080[]
                            __frontier_24974_to_sparse_25080 = glam_release!(__frontier_24974_to_sparse_25080, glam_args)
                            _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                            _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25066, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a9b9d8bc2ef4267af1064275ff0901f(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_use_dense_25066, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                        else
                            __frontier_24974_to_sparse_25080 = glam_release!(__frontier_24974_to_sparse_25080, glam_args)
                        end
                    else
                        _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                        _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24997, 0), finch_size(G, 1), ))
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25066, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5e78c37f583b406a8a1d8e4f032ae9b7(_frontier_alt_24997, G, unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25066, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _unvisited_alt_25013, _unvisited_in_dense_25016, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_24974, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), finch_size(G, 1))
                    end
                    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_338b8471b10b4f0da748c0e3923643e8(__frontier_24974_use_dense_25066, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_in_dense_25064)
                    __frontier_24974_use_dense_25066 = glam_release!(__frontier_24974_use_dense_25066, glam_args)
                else
                    _push_pull_condition_24996 = glam_release!(_push_pull_condition_24996, glam_args)
                    ___frontier_24974_alt_25061_size_25082 = glam_size(__frontier_24974_alt_25061, 0)
                    ___frontier_24974_alt_25061_size_25083 = glam_size(__frontier_24974_alt_25061, 1)
                    __frontier_alt_24997_stored_25084 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 0)
                    _unvisited_stored_25085 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                    _unvisited_stored_25087 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                    __frontier_alt_24997_size_25088 = glam_size(_frontier_alt_24997, 1)
                    __frontier_24974_est_25090 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24974_use_dense_25081 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25081, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_215c4d52f8c94d5b91c4b58174379c09(__frontier_alt_24997_stored_25084, _unvisited_stored_25085, __G_T_24985_stored_25086, _unvisited_stored_25087, __frontier_alt_24997_size_25088, __G_T_24985_stored_25089, ___frontier_24974_alt_25061_size_25082, ___frontier_24974_alt_25061_size_25083, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_est_25090, __frontier_24974_use_dense_25081)
                    ___frontier_24974_alt_25061_size_25082 = glam_release!(___frontier_24974_alt_25061_size_25082, glam_args)
                    ___frontier_24974_alt_25061_size_25083 = glam_release!(___frontier_24974_alt_25061_size_25083, glam_args)
                    __frontier_24974_est_25090 = glam_release!(__frontier_24974_est_25090, glam_args)
                    __frontier_alt_24997_size_25088 = glam_release!(__frontier_alt_24997_size_25088, glam_args)
                    __frontier_alt_24997_stored_25084 = glam_release!(__frontier_alt_24997_stored_25084, glam_args)
                    _unvisited_stored_25085 = glam_release!(_unvisited_stored_25085, glam_args)
                    _unvisited_stored_25087 = glam_release!(_unvisited_stored_25087, glam_args)
                    if __frontier_24974_use_dense_25081[]
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
                        __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
                        __frontier_24974_alt_25061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24997, 0), finch_size(_G_T_24985, 0), ))
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_27826 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_24974_alt_25061_nnz_count_25065_local_27933 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24974_alt_25061_nnz_count_25065, ) = kernel_bf5b3493aec74cf1ac426b84e374ce0d(_frontier_alt_24997, _G_T_24985, unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, _short_circuit_27826, ____frontier_24974_alt_25061_nnz_count_25065_local_27933, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), finch_size(_G_T_24985, 0))
                        ____frontier_24974_alt_25061_nnz_count_25065_local_27933 = glam_release!(____frontier_24974_alt_25061_nnz_count_25065_local_27933, glam_args)
                        __frontier_24974_use_dense_25081 = glam_release!(__frontier_24974_use_dense_25081, glam_args)
                        _short_circuit_27826 = glam_release!(_short_circuit_27826, glam_args)
                        ___frontier_24974_alt_25061_stored_25091 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
                        ___frontier_24974_alt_25061_stored_25092 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
                        ___frontier_24974_alt_25061_size_25093 = glam_size(__frontier_24974_alt_25061, 0)
                        ___frontier_24974_alt_25061_size_25094 = glam_size(__frontier_24974_alt_25061, 1)
                        __frontier_24974_use_dense_25081 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24974_to_sparse_25095 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_to_sparse_25095, __frontier_24974_use_dense_25081, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7148d2ce517d48d5ad280d2c5926ba49(___frontier_24974_alt_25061_stored_25091, ___frontier_24974_alt_25061_stored_25092, ___frontier_24974_alt_25061_size_25093, ___frontier_24974_alt_25061_size_25094, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_use_dense_25081, __frontier_24974_to_sparse_25095)
                        ___frontier_24974_alt_25061_size_25093 = glam_release!(___frontier_24974_alt_25061_size_25093, glam_args)
                        ___frontier_24974_alt_25061_size_25094 = glam_release!(___frontier_24974_alt_25061_size_25094, glam_args)
                        ___frontier_24974_alt_25061_stored_25091 = glam_release!(___frontier_24974_alt_25061_stored_25091, glam_args)
                        ___frontier_24974_alt_25061_stored_25092 = glam_release!(___frontier_24974_alt_25061_stored_25092, glam_args)
                        if __frontier_24974_to_sparse_25095[]
                            __frontier_24974_to_sparse_25095 = glam_release!(__frontier_24974_to_sparse_25095, glam_args)
                            _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                            _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25081, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a9b9d8bc2ef4267af1064275ff0901f(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_use_dense_25081, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                        else
                            __frontier_24974_to_sparse_25095 = glam_release!(__frontier_24974_to_sparse_25095, glam_args)
                        end
                    else
                        _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                        _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24997, 0), finch_size(_G_T_24985, 0), ))
                        _short_circuit_27936 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25081, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_25bcc14ae5a04ea5bffe5a42e0bf9c27(_frontier_alt_24997, _G_T_24985, unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25081, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_24974, _short_circuit_27936, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), finch_size(_G_T_24985, 0))
                        _short_circuit_27936 = glam_release!(_short_circuit_27936, glam_args)
                    end
                    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_338b8471b10b4f0da748c0e3923643e8(__frontier_24974_use_dense_25081, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_in_dense_25064)
                    __frontier_24974_use_dense_25081 = glam_release!(__frontier_24974_use_dense_25081, glam_args)
                end
            else
                _unvisited_use_dense_25018 = glam_release!(_unvisited_use_dense_25018, glam_args)
                _unvisited_stored_24987 = glam_dimension_size(_unvisited_alt_25013, 0)
                _frontier_stored_24988 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 1)
                _unvisited_stored_24991 = glam_dimension_size(_unvisited_alt_25013, 1)
                _push_pull_cost_24994 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_24995 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_24996 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _push_pull_condition_24996, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7a887e7a7d72438fbcd3ca464626bda4(_frontier_stored_24986, _unvisited_stored_24987, _frontier_stored_24988, _G_stored_24989, _G_stored_24990, _unvisited_stored_24991, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_24994, _push_pull_cost_24995, _push_pull_condition_24996)
                _frontier_stored_24986 = glam_release!(_frontier_stored_24986, glam_args)
                _frontier_stored_24988 = glam_release!(_frontier_stored_24988, glam_args)
                _push_pull_cost_24994 = glam_release!(_push_pull_cost_24994, glam_args)
                _push_pull_cost_24995 = glam_release!(_push_pull_cost_24995, glam_args)
                _unvisited_stored_24987 = glam_release!(_unvisited_stored_24987, glam_args)
                _unvisited_stored_24991 = glam_release!(_unvisited_stored_24991, glam_args)
                if _push_pull_condition_24996[]
                    _push_pull_condition_24996 = glam_release!(_push_pull_condition_24996, glam_args)
                    ___frontier_24974_alt_25061_size_25097 = glam_size(__frontier_24974_alt_25061, 0)
                    ___frontier_24974_alt_25061_size_25098 = glam_size(__frontier_24974_alt_25061, 1)
                    __frontier_alt_24997_stored_25099 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 0)
                    __unvisited_alt_25013_stored_25100 = glam_dimension_size(_unvisited_alt_25013, 0)
                    __frontier_alt_24997_stored_25101 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 1)
                    __unvisited_alt_25013_stored_25104 = glam_dimension_size(_unvisited_alt_25013, 1)
                    __frontier_24974_est_25105 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24974_use_dense_25096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25096, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d812db537b454bcda8b3c5bb9f86a90a(__frontier_alt_24997_stored_25099, __unvisited_alt_25013_stored_25100, __frontier_alt_24997_stored_25101, _G_stored_25102, _G_stored_25103, __unvisited_alt_25013_stored_25104, ___frontier_24974_alt_25061_size_25097, ___frontier_24974_alt_25061_size_25098, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_est_25105, __frontier_24974_use_dense_25096)
                    ___frontier_24974_alt_25061_size_25097 = glam_release!(___frontier_24974_alt_25061_size_25097, glam_args)
                    ___frontier_24974_alt_25061_size_25098 = glam_release!(___frontier_24974_alt_25061_size_25098, glam_args)
                    __frontier_24974_est_25105 = glam_release!(__frontier_24974_est_25105, glam_args)
                    __frontier_alt_24997_stored_25099 = glam_release!(__frontier_alt_24997_stored_25099, glam_args)
                    __frontier_alt_24997_stored_25101 = glam_release!(__frontier_alt_24997_stored_25101, glam_args)
                    __unvisited_alt_25013_stored_25100 = glam_release!(__unvisited_alt_25013_stored_25100, glam_args)
                    __unvisited_alt_25013_stored_25104 = glam_release!(__unvisited_alt_25013_stored_25104, glam_args)
                    if __frontier_24974_use_dense_25096[]
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
                        __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
                        __frontier_24974_alt_25061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24997, 0), finch_size(G, 1), ))
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_24974_alt_25061_nnz_count_25065_local_28694 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24974_alt_25061_nnz_count_25065, ) = kernel_cb4ee6ab9c9f46029ec08e2856de1740(_frontier_alt_24997, G, _unvisited_alt_25013, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_in_dense_25016, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, ____frontier_24974_alt_25061_nnz_count_25065_local_28694, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), finch_size(G, 1))
                        ____frontier_24974_alt_25061_nnz_count_25065_local_28694 = glam_release!(____frontier_24974_alt_25061_nnz_count_25065_local_28694, glam_args)
                        __frontier_24974_use_dense_25096 = glam_release!(__frontier_24974_use_dense_25096, glam_args)
                        ___frontier_24974_alt_25061_stored_25106 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
                        ___frontier_24974_alt_25061_stored_25107 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
                        ___frontier_24974_alt_25061_size_25108 = glam_size(__frontier_24974_alt_25061, 0)
                        ___frontier_24974_alt_25061_size_25109 = glam_size(__frontier_24974_alt_25061, 1)
                        __frontier_24974_use_dense_25096 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24974_to_sparse_25110 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_to_sparse_25110, __frontier_24974_use_dense_25096, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7148d2ce517d48d5ad280d2c5926ba49(___frontier_24974_alt_25061_stored_25106, ___frontier_24974_alt_25061_stored_25107, ___frontier_24974_alt_25061_size_25108, ___frontier_24974_alt_25061_size_25109, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_use_dense_25096, __frontier_24974_to_sparse_25110)
                        ___frontier_24974_alt_25061_size_25108 = glam_release!(___frontier_24974_alt_25061_size_25108, glam_args)
                        ___frontier_24974_alt_25061_size_25109 = glam_release!(___frontier_24974_alt_25061_size_25109, glam_args)
                        ___frontier_24974_alt_25061_stored_25106 = glam_release!(___frontier_24974_alt_25061_stored_25106, glam_args)
                        ___frontier_24974_alt_25061_stored_25107 = glam_release!(___frontier_24974_alt_25061_stored_25107, glam_args)
                        if __frontier_24974_to_sparse_25110[]
                            __frontier_24974_to_sparse_25110 = glam_release!(__frontier_24974_to_sparse_25110, glam_args)
                            _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                            _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25096, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a9b9d8bc2ef4267af1064275ff0901f(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_use_dense_25096, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                        else
                            __frontier_24974_to_sparse_25110 = glam_release!(__frontier_24974_to_sparse_25110, glam_args)
                        end
                    else
                        _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                        _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24997, 0), finch_size(G, 1), ))
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25096, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_349604e9397b415bbff7422d54090278(_frontier_alt_24997, G, _unvisited_alt_25013, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25096, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _unvisited_in_dense_25016, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), finch_size(G, 1))
                    end
                    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_338b8471b10b4f0da748c0e3923643e8(__frontier_24974_use_dense_25096, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_in_dense_25064)
                    __frontier_24974_use_dense_25096 = glam_release!(__frontier_24974_use_dense_25096, glam_args)
                else
                    _push_pull_condition_24996 = glam_release!(_push_pull_condition_24996, glam_args)
                    ___frontier_24974_alt_25061_size_25112 = glam_size(__frontier_24974_alt_25061, 0)
                    ___frontier_24974_alt_25061_size_25113 = glam_size(__frontier_24974_alt_25061, 1)
                    __frontier_alt_24997_stored_25114 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 0)
                    __unvisited_alt_25013_stored_25115 = glam_dimension_size(_unvisited_alt_25013, 0)
                    __unvisited_alt_25013_stored_25117 = glam_dimension_size(_unvisited_alt_25013, 1)
                    __frontier_alt_24997_size_25118 = glam_size(_frontier_alt_24997, 1)
                    __frontier_24974_est_25120 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24974_use_dense_25111 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25111, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_31a1220102a34afb8dd2bf5a5ebda319(__frontier_alt_24997_stored_25114, __unvisited_alt_25013_stored_25115, __G_T_24985_stored_25116, __unvisited_alt_25013_stored_25117, __frontier_alt_24997_size_25118, __G_T_24985_stored_25119, ___frontier_24974_alt_25061_size_25112, ___frontier_24974_alt_25061_size_25113, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_est_25120, __frontier_24974_use_dense_25111)
                    ___frontier_24974_alt_25061_size_25112 = glam_release!(___frontier_24974_alt_25061_size_25112, glam_args)
                    ___frontier_24974_alt_25061_size_25113 = glam_release!(___frontier_24974_alt_25061_size_25113, glam_args)
                    __frontier_24974_est_25120 = glam_release!(__frontier_24974_est_25120, glam_args)
                    __frontier_alt_24997_size_25118 = glam_release!(__frontier_alt_24997_size_25118, glam_args)
                    __frontier_alt_24997_stored_25114 = glam_release!(__frontier_alt_24997_stored_25114, glam_args)
                    __unvisited_alt_25013_stored_25115 = glam_release!(__unvisited_alt_25013_stored_25115, glam_args)
                    __unvisited_alt_25013_stored_25117 = glam_release!(__unvisited_alt_25013_stored_25117, glam_args)
                    if __frontier_24974_use_dense_25111[]
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
                        __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
                        __frontier_24974_alt_25061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_24997, 0), finch_size(_G_T_24985, 0), ))
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_29233 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_24974_alt_25061_nnz_count_25065_local_29340 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24974_alt_25061_nnz_count_25065, ) = kernel_014d2ea082a64259abe285bfeb373e15(_frontier_alt_24997, _G_T_24985, _unvisited_alt_25013, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, _short_circuit_29233, ____frontier_24974_alt_25061_nnz_count_25065_local_29340, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), finch_size(_G_T_24985, 0))
                        ____frontier_24974_alt_25061_nnz_count_25065_local_29340 = glam_release!(____frontier_24974_alt_25061_nnz_count_25065_local_29340, glam_args)
                        __frontier_24974_use_dense_25111 = glam_release!(__frontier_24974_use_dense_25111, glam_args)
                        _short_circuit_29233 = glam_release!(_short_circuit_29233, glam_args)
                        ___frontier_24974_alt_25061_stored_25121 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
                        ___frontier_24974_alt_25061_stored_25122 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
                        ___frontier_24974_alt_25061_size_25123 = glam_size(__frontier_24974_alt_25061, 0)
                        ___frontier_24974_alt_25061_size_25124 = glam_size(__frontier_24974_alt_25061, 1)
                        __frontier_24974_use_dense_25111 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24974_to_sparse_25125 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_to_sparse_25125, __frontier_24974_use_dense_25111, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7148d2ce517d48d5ad280d2c5926ba49(___frontier_24974_alt_25061_stored_25121, ___frontier_24974_alt_25061_stored_25122, ___frontier_24974_alt_25061_size_25123, ___frontier_24974_alt_25061_size_25124, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_use_dense_25111, __frontier_24974_to_sparse_25125)
                        ___frontier_24974_alt_25061_size_25123 = glam_release!(___frontier_24974_alt_25061_size_25123, glam_args)
                        ___frontier_24974_alt_25061_size_25124 = glam_release!(___frontier_24974_alt_25061_size_25124, glam_args)
                        ___frontier_24974_alt_25061_stored_25121 = glam_release!(___frontier_24974_alt_25061_stored_25121, glam_args)
                        ___frontier_24974_alt_25061_stored_25122 = glam_release!(___frontier_24974_alt_25061_stored_25122, glam_args)
                        if __frontier_24974_to_sparse_25125[]
                            __frontier_24974_to_sparse_25125 = glam_release!(__frontier_24974_to_sparse_25125, glam_args)
                            _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                            _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25111, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a9b9d8bc2ef4267af1064275ff0901f(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_use_dense_25111, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                        else
                            __frontier_24974_to_sparse_25125 = glam_release!(__frontier_24974_to_sparse_25125, glam_args)
                        end
                    else
                        _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                        _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24997, 0), finch_size(_G_T_24985, 0), ))
                        _short_circuit_29343 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25111, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_df9b931154a8440fbe4db85a0e0dbdaa(_frontier_alt_24997, _G_T_24985, _unvisited_alt_25013, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25111, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, _short_circuit_29343, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), finch_size(_G_T_24985, 0))
                        _short_circuit_29343 = glam_release!(_short_circuit_29343, glam_args)
                    end
                    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_338b8471b10b4f0da748c0e3923643e8(__frontier_24974_use_dense_25111, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_in_dense_25064)
                    __frontier_24974_use_dense_25111 = glam_release!(__frontier_24974_use_dense_25111, glam_args)
                end
            end
        else
            _frontier_in_dense_25000 = glam_release!(_frontier_in_dense_25000, glam_args)
            _init_arg_24981 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_24981_local_25796 = Finch.Scalar{0, Int64}(0)
            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a739f293cae74aaf9b7d1e58b9ec0eb9(paths, frontier, d, H, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, W, bc_update, nS0, unvisited, upd, _init_arg_24981, __init_arg_24981_local_25796, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_24981_local_25796 = glam_release!(__init_arg_24981_local_25796, glam_args)
            _init_arg_24981 = glam_release!(_init_arg_24981, glam_args)
            if _unvisited_in_dense_25016[]
                _unvisited_in_dense_25016 = glam_release!(_unvisited_in_dense_25016, glam_args)
                _unvisited_size_25040 = glam_size(unvisited, 0)
                _unvisited_size_25041 = glam_size(unvisited, 1)
                _unvisited_stored_25042 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                _unvisited_stored_25043 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                _unvisited_est_25044 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_25039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_379df927f1894a7d8440437ea7304022(_unvisited_stored_25042, _unvisited_stored_25043, _unvisited_size_25040, _unvisited_size_25041, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_25044, _unvisited_use_dense_25039)
                _unvisited_est_25044 = glam_release!(_unvisited_est_25044, glam_args)
                _unvisited_size_25040 = glam_release!(_unvisited_size_25040, glam_args)
                _unvisited_size_25041 = glam_release!(_unvisited_size_25041, glam_args)
                _unvisited_stored_25042 = glam_release!(_unvisited_stored_25042, glam_args)
                _unvisited_stored_25043 = glam_release!(_unvisited_stored_25043, glam_args)
                if _unvisited_use_dense_25039[]
                    _unvisited_nnz_delta_29977 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_29977_local_30083 = Finch.Scalar{0, Int64}(0)
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_25017, ) = kernel_ed9474efd0464fd3bba548b858cc110f(unvisited, frontier, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_25017, _unvisited_nnz_delta_29977, __unvisited_nnz_delta_29977_local_30083, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_29977_local_30083 = glam_release!(__unvisited_nnz_delta_29977_local_30083, glam_args)
                    _unvisited_nnz_delta_29977 = glam_release!(_unvisited_nnz_delta_29977, glam_args)
                    _unvisited_use_dense_25039 = glam_release!(_unvisited_use_dense_25039, glam_args)
                    _unvisited_stored_25045 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                    _unvisited_stored_25046 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                    _unvisited_size_25047 = glam_size(unvisited, 0)
                    _unvisited_size_25048 = glam_size(unvisited, 1)
                    _unvisited_use_dense_25039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_25049 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_to_sparse_25049, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a824841fae664769999217fa43127b32(_unvisited_stored_25045, _unvisited_stored_25046, _unvisited_size_25047, _unvisited_size_25048, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_25039, _unvisited_to_sparse_25049)
                    _unvisited_size_25047 = glam_release!(_unvisited_size_25047, glam_args)
                    _unvisited_size_25048 = glam_release!(_unvisited_size_25048, glam_args)
                    _unvisited_stored_25045 = glam_release!(_unvisited_stored_25045, glam_args)
                    _unvisited_stored_25046 = glam_release!(_unvisited_stored_25046, glam_args)
                    if _unvisited_to_sparse_25049[]
                        _unvisited_to_sparse_25049 = glam_release!(_unvisited_to_sparse_25049, glam_args)
                        _unvisited_alt_25013 = glam_release!(_unvisited_alt_25013, glam_args)
                        _unvisited_alt_25013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_80085a2002dd433d835c6617d5741a97(unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25013, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_25049 = glam_release!(_unvisited_to_sparse_25049, glam_args)
                    end
                else
                    _unvisited_alt_25013 = glam_release!(_unvisited_alt_25013, glam_args)
                    _unvisited_alt_25013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_aa3441681aaa4e9295a2f03b1356ad80(unvisited, frontier, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_use_dense_25039, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_25013, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_25016 = glam_release!(_unvisited_in_dense_25016, glam_args)
                _unvisited_size_25050 = glam_size(unvisited, 0)
                _unvisited_size_25051 = glam_size(unvisited, 1)
                __unvisited_alt_25013_stored_25052 = glam_dimension_size(_unvisited_alt_25013, 0)
                __unvisited_alt_25013_stored_25053 = glam_dimension_size(_unvisited_alt_25013, 1)
                _unvisited_est_25054 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_25039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_379df927f1894a7d8440437ea7304022(__unvisited_alt_25013_stored_25052, __unvisited_alt_25013_stored_25053, _unvisited_size_25050, _unvisited_size_25051, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_25054, _unvisited_use_dense_25039)
                __unvisited_alt_25013_stored_25052 = glam_release!(__unvisited_alt_25013_stored_25052, glam_args)
                __unvisited_alt_25013_stored_25053 = glam_release!(__unvisited_alt_25013_stored_25053, glam_args)
                _unvisited_est_25054 = glam_release!(_unvisited_est_25054, glam_args)
                _unvisited_size_25050 = glam_release!(_unvisited_size_25050, glam_args)
                _unvisited_size_25051 = glam_release!(_unvisited_size_25051, glam_args)
                if _unvisited_use_dense_25039[]
                    _unvisited_nnz_count_25017 = glam_release!(_unvisited_nnz_count_25017, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_25013, 0), finch_size(_unvisited_alt_25013, 1), ))
                    _unvisited_nnz_count_25017 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_25017_local_30607 = Finch.Scalar{0, Int64}(0)
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_25017, ) = kernel_8e2d959397b74dc0b546541753cfdb69(_unvisited_alt_25013, frontier, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_25017, __unvisited_nnz_count_25017_local_30607, finch_size(_unvisited_alt_25013, 0), finch_size(_unvisited_alt_25013, 1))
                    __unvisited_nnz_count_25017_local_30607 = glam_release!(__unvisited_nnz_count_25017_local_30607, glam_args)
                    _unvisited_use_dense_25039 = glam_release!(_unvisited_use_dense_25039, glam_args)
                    _unvisited_stored_25055 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                    _unvisited_stored_25056 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                    _unvisited_size_25057 = glam_size(unvisited, 0)
                    _unvisited_size_25058 = glam_size(unvisited, 1)
                    _unvisited_use_dense_25039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_25059 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_to_sparse_25059, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a824841fae664769999217fa43127b32(_unvisited_stored_25055, _unvisited_stored_25056, _unvisited_size_25057, _unvisited_size_25058, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_25039, _unvisited_to_sparse_25059)
                    _unvisited_size_25057 = glam_release!(_unvisited_size_25057, glam_args)
                    _unvisited_size_25058 = glam_release!(_unvisited_size_25058, glam_args)
                    _unvisited_stored_25055 = glam_release!(_unvisited_stored_25055, glam_args)
                    _unvisited_stored_25056 = glam_release!(_unvisited_stored_25056, glam_args)
                    if _unvisited_to_sparse_25059[]
                        _unvisited_to_sparse_25059 = glam_release!(_unvisited_to_sparse_25059, glam_args)
                        _unvisited_alt_25013 = glam_release!(_unvisited_alt_25013, glam_args)
                        _unvisited_alt_25013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_80085a2002dd433d835c6617d5741a97(unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_25013, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_25059 = glam_release!(_unvisited_to_sparse_25059, glam_args)
                    end
                else
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_31de56a50a65445bb93418189f6f6581(_unvisited_alt_25013, frontier, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_use_dense_25039, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_25013, 0), finch_size(_unvisited_alt_25013, 1))
                end
            end
            _unvisited_in_dense_25016 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, _unvisited_use_dense_25039, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c7dde7f96ec147958ef5543a7e8709a7(_unvisited_use_dense_25039, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_25016)
            _frontier_stored_24986 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_25039[]
                _unvisited_use_dense_25039 = glam_release!(_unvisited_use_dense_25039, glam_args)
                _unvisited_stored_24987 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                _frontier_stored_24988 = glam_dimension_size(frontier, 1)
                _unvisited_stored_24991 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                _push_pull_cost_24994 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_24995 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_24996 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _push_pull_condition_24996, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7a887e7a7d72438fbcd3ca464626bda4(_frontier_stored_24986, _unvisited_stored_24987, _frontier_stored_24988, _G_stored_24989, _G_stored_24990, _unvisited_stored_24991, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_24994, _push_pull_cost_24995, _push_pull_condition_24996)
                _frontier_stored_24986 = glam_release!(_frontier_stored_24986, glam_args)
                _frontier_stored_24988 = glam_release!(_frontier_stored_24988, glam_args)
                _push_pull_cost_24994 = glam_release!(_push_pull_cost_24994, glam_args)
                _push_pull_cost_24995 = glam_release!(_push_pull_cost_24995, glam_args)
                _unvisited_stored_24987 = glam_release!(_unvisited_stored_24987, glam_args)
                _unvisited_stored_24991 = glam_release!(_unvisited_stored_24991, glam_args)
                if _push_pull_condition_24996[]
                    _push_pull_condition_24996 = glam_release!(_push_pull_condition_24996, glam_args)
                    ___frontier_24974_alt_25061_size_25127 = glam_size(__frontier_24974_alt_25061, 0)
                    ___frontier_24974_alt_25061_size_25128 = glam_size(__frontier_24974_alt_25061, 1)
                    _frontier_stored_25129 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_25130 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                    _frontier_stored_25131 = glam_dimension_size(frontier, 1)
                    _unvisited_stored_25134 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                    __frontier_24974_est_25135 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24974_use_dense_25126 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25126, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_429c5fed77d64550a321e836a05ba779(_frontier_stored_25129, _unvisited_stored_25130, _frontier_stored_25131, _G_stored_25132, _G_stored_25133, _unvisited_stored_25134, ___frontier_24974_alt_25061_size_25127, ___frontier_24974_alt_25061_size_25128, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_est_25135, __frontier_24974_use_dense_25126)
                    ___frontier_24974_alt_25061_size_25127 = glam_release!(___frontier_24974_alt_25061_size_25127, glam_args)
                    ___frontier_24974_alt_25061_size_25128 = glam_release!(___frontier_24974_alt_25061_size_25128, glam_args)
                    __frontier_24974_est_25135 = glam_release!(__frontier_24974_est_25135, glam_args)
                    _frontier_stored_25129 = glam_release!(_frontier_stored_25129, glam_args)
                    _frontier_stored_25131 = glam_release!(_frontier_stored_25131, glam_args)
                    _unvisited_stored_25130 = glam_release!(_unvisited_stored_25130, glam_args)
                    _unvisited_stored_25134 = glam_release!(_unvisited_stored_25134, glam_args)
                    if __frontier_24974_use_dense_25126[]
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
                        __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
                        __frontier_24974_alt_25061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_24974_alt_25061_nnz_count_25065_local_31255 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24974_alt_25061_nnz_count_25065, ) = kernel_ab0d9b9d5f5843d88986ec8d50d22c9e(frontier, G, unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, H, W, bc_update, d, nS0, paths, upd, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, ____frontier_24974_alt_25061_nnz_count_25065_local_31255, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_24974_alt_25061_nnz_count_25065_local_31255 = glam_release!(____frontier_24974_alt_25061_nnz_count_25065_local_31255, glam_args)
                        __frontier_24974_use_dense_25126 = glam_release!(__frontier_24974_use_dense_25126, glam_args)
                        ___frontier_24974_alt_25061_stored_25136 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
                        ___frontier_24974_alt_25061_stored_25137 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
                        ___frontier_24974_alt_25061_size_25138 = glam_size(__frontier_24974_alt_25061, 0)
                        ___frontier_24974_alt_25061_size_25139 = glam_size(__frontier_24974_alt_25061, 1)
                        __frontier_24974_use_dense_25126 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24974_to_sparse_25140 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_to_sparse_25140, __frontier_24974_use_dense_25126, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7148d2ce517d48d5ad280d2c5926ba49(___frontier_24974_alt_25061_stored_25136, ___frontier_24974_alt_25061_stored_25137, ___frontier_24974_alt_25061_size_25138, ___frontier_24974_alt_25061_size_25139, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_use_dense_25126, __frontier_24974_to_sparse_25140)
                        ___frontier_24974_alt_25061_size_25138 = glam_release!(___frontier_24974_alt_25061_size_25138, glam_args)
                        ___frontier_24974_alt_25061_size_25139 = glam_release!(___frontier_24974_alt_25061_size_25139, glam_args)
                        ___frontier_24974_alt_25061_stored_25136 = glam_release!(___frontier_24974_alt_25061_stored_25136, glam_args)
                        ___frontier_24974_alt_25061_stored_25137 = glam_release!(___frontier_24974_alt_25061_stored_25137, glam_args)
                        if __frontier_24974_to_sparse_25140[]
                            __frontier_24974_to_sparse_25140 = glam_release!(__frontier_24974_to_sparse_25140, glam_args)
                            _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                            _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25126, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a9b9d8bc2ef4267af1064275ff0901f(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_use_dense_25126, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                        else
                            __frontier_24974_to_sparse_25140 = glam_release!(__frontier_24974_to_sparse_25140, glam_args)
                        end
                    else
                        _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                        _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25126, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_afa3a8534c404ad892d63984816d5798(frontier, G, unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25126, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, H, W, bc_update, d, nS0, paths, upd, _frontier_24974, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_338b8471b10b4f0da748c0e3923643e8(__frontier_24974_use_dense_25126, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_in_dense_25064)
                    __frontier_24974_use_dense_25126 = glam_release!(__frontier_24974_use_dense_25126, glam_args)
                else
                    _push_pull_condition_24996 = glam_release!(_push_pull_condition_24996, glam_args)
                    ___frontier_24974_alt_25061_size_25142 = glam_size(__frontier_24974_alt_25061, 0)
                    ___frontier_24974_alt_25061_size_25143 = glam_size(__frontier_24974_alt_25061, 1)
                    _frontier_stored_25144 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_25145 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 0)
                    _unvisited_stored_25147 = glam_nnz(unvisited, _unvisited_nnz_count_25017, 1)
                    _frontier_stored_25148 = glam_dimension_size(frontier, 1)
                    __frontier_24974_est_25150 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24974_use_dense_25141 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25141, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_80b0490bd29c4425b6359e97d203eb52(_frontier_stored_25144, _unvisited_stored_25145, __G_T_24985_stored_25146, _unvisited_stored_25147, _frontier_stored_25148, __G_T_24985_stored_25149, ___frontier_24974_alt_25061_size_25142, ___frontier_24974_alt_25061_size_25143, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_est_25150, __frontier_24974_use_dense_25141)
                    ___frontier_24974_alt_25061_size_25142 = glam_release!(___frontier_24974_alt_25061_size_25142, glam_args)
                    ___frontier_24974_alt_25061_size_25143 = glam_release!(___frontier_24974_alt_25061_size_25143, glam_args)
                    __frontier_24974_est_25150 = glam_release!(__frontier_24974_est_25150, glam_args)
                    _frontier_stored_25144 = glam_release!(_frontier_stored_25144, glam_args)
                    _frontier_stored_25148 = glam_release!(_frontier_stored_25148, glam_args)
                    _unvisited_stored_25145 = glam_release!(_unvisited_stored_25145, glam_args)
                    _unvisited_stored_25147 = glam_release!(_unvisited_stored_25147, glam_args)
                    if __frontier_24974_use_dense_25141[]
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
                        __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
                        __frontier_24974_alt_25061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_24985, 0), ))
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_31794 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_24974_alt_25061_nnz_count_25065_local_31901 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24974_alt_25061_nnz_count_25065, ) = kernel_978e2ef0c76b4f6dab0b54dc6c7ad520(frontier, _G_T_24985, unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, upd, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, _short_circuit_31794, ____frontier_24974_alt_25061_nnz_count_25065_local_31901, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_24985, 0))
                        ____frontier_24974_alt_25061_nnz_count_25065_local_31901 = glam_release!(____frontier_24974_alt_25061_nnz_count_25065_local_31901, glam_args)
                        __frontier_24974_use_dense_25141 = glam_release!(__frontier_24974_use_dense_25141, glam_args)
                        _short_circuit_31794 = glam_release!(_short_circuit_31794, glam_args)
                        ___frontier_24974_alt_25061_stored_25151 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
                        ___frontier_24974_alt_25061_stored_25152 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
                        ___frontier_24974_alt_25061_size_25153 = glam_size(__frontier_24974_alt_25061, 0)
                        ___frontier_24974_alt_25061_size_25154 = glam_size(__frontier_24974_alt_25061, 1)
                        __frontier_24974_use_dense_25141 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24974_to_sparse_25155 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_to_sparse_25155, __frontier_24974_use_dense_25141, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7148d2ce517d48d5ad280d2c5926ba49(___frontier_24974_alt_25061_stored_25151, ___frontier_24974_alt_25061_stored_25152, ___frontier_24974_alt_25061_size_25153, ___frontier_24974_alt_25061_size_25154, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_use_dense_25141, __frontier_24974_to_sparse_25155)
                        ___frontier_24974_alt_25061_size_25153 = glam_release!(___frontier_24974_alt_25061_size_25153, glam_args)
                        ___frontier_24974_alt_25061_size_25154 = glam_release!(___frontier_24974_alt_25061_size_25154, glam_args)
                        ___frontier_24974_alt_25061_stored_25151 = glam_release!(___frontier_24974_alt_25061_stored_25151, glam_args)
                        ___frontier_24974_alt_25061_stored_25152 = glam_release!(___frontier_24974_alt_25061_stored_25152, glam_args)
                        if __frontier_24974_to_sparse_25155[]
                            __frontier_24974_to_sparse_25155 = glam_release!(__frontier_24974_to_sparse_25155, glam_args)
                            _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                            _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25141, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a9b9d8bc2ef4267af1064275ff0901f(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_use_dense_25141, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                        else
                            __frontier_24974_to_sparse_25155 = glam_release!(__frontier_24974_to_sparse_25155, glam_args)
                        end
                    else
                        _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                        _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_24985, 0), ))
                        _short_circuit_31904 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25141, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ce6eb44ded27474c9e27cbb5e41708ed(frontier, _G_T_24985, unvisited, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25141, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, upd, _frontier_24974, _short_circuit_31904, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_24985, 0))
                        _short_circuit_31904 = glam_release!(_short_circuit_31904, glam_args)
                    end
                    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_338b8471b10b4f0da748c0e3923643e8(__frontier_24974_use_dense_25141, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_in_dense_25064)
                    __frontier_24974_use_dense_25141 = glam_release!(__frontier_24974_use_dense_25141, glam_args)
                end
            else
                _unvisited_use_dense_25039 = glam_release!(_unvisited_use_dense_25039, glam_args)
                _unvisited_stored_24987 = glam_dimension_size(_unvisited_alt_25013, 0)
                _frontier_stored_24988 = glam_dimension_size(frontier, 1)
                _unvisited_stored_24991 = glam_dimension_size(_unvisited_alt_25013, 1)
                _push_pull_cost_24994 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_24995 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_24996 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _push_pull_condition_24996, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7a887e7a7d72438fbcd3ca464626bda4(_frontier_stored_24986, _unvisited_stored_24987, _frontier_stored_24988, _G_stored_24989, _G_stored_24990, _unvisited_stored_24991, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_24994, _push_pull_cost_24995, _push_pull_condition_24996)
                _frontier_stored_24986 = glam_release!(_frontier_stored_24986, glam_args)
                _frontier_stored_24988 = glam_release!(_frontier_stored_24988, glam_args)
                _push_pull_cost_24994 = glam_release!(_push_pull_cost_24994, glam_args)
                _push_pull_cost_24995 = glam_release!(_push_pull_cost_24995, glam_args)
                _unvisited_stored_24987 = glam_release!(_unvisited_stored_24987, glam_args)
                _unvisited_stored_24991 = glam_release!(_unvisited_stored_24991, glam_args)
                if _push_pull_condition_24996[]
                    _push_pull_condition_24996 = glam_release!(_push_pull_condition_24996, glam_args)
                    ___frontier_24974_alt_25061_size_25157 = glam_size(__frontier_24974_alt_25061, 0)
                    ___frontier_24974_alt_25061_size_25158 = glam_size(__frontier_24974_alt_25061, 1)
                    _frontier_stored_25159 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_25013_stored_25160 = glam_dimension_size(_unvisited_alt_25013, 0)
                    _frontier_stored_25161 = glam_dimension_size(frontier, 1)
                    __unvisited_alt_25013_stored_25164 = glam_dimension_size(_unvisited_alt_25013, 1)
                    __frontier_24974_est_25165 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24974_use_dense_25156 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25156, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8166445dbc574c88b1e8d585dcf17e98(_frontier_stored_25159, __unvisited_alt_25013_stored_25160, _frontier_stored_25161, _G_stored_25162, _G_stored_25163, __unvisited_alt_25013_stored_25164, ___frontier_24974_alt_25061_size_25157, ___frontier_24974_alt_25061_size_25158, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_est_25165, __frontier_24974_use_dense_25156)
                    ___frontier_24974_alt_25061_size_25157 = glam_release!(___frontier_24974_alt_25061_size_25157, glam_args)
                    ___frontier_24974_alt_25061_size_25158 = glam_release!(___frontier_24974_alt_25061_size_25158, glam_args)
                    __frontier_24974_est_25165 = glam_release!(__frontier_24974_est_25165, glam_args)
                    __unvisited_alt_25013_stored_25160 = glam_release!(__unvisited_alt_25013_stored_25160, glam_args)
                    __unvisited_alt_25013_stored_25164 = glam_release!(__unvisited_alt_25013_stored_25164, glam_args)
                    _frontier_stored_25159 = glam_release!(_frontier_stored_25159, glam_args)
                    _frontier_stored_25161 = glam_release!(_frontier_stored_25161, glam_args)
                    if __frontier_24974_use_dense_25156[]
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
                        __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
                        __frontier_24974_alt_25061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_24974_alt_25061_nnz_count_25065_local_32662 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24974_alt_25061_nnz_count_25065, ) = kernel_b5dac93ff7a44f5fa85aedce559f17bd(frontier, G, _unvisited_alt_25013, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_in_dense_25016, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, ____frontier_24974_alt_25061_nnz_count_25065_local_32662, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_24974_alt_25061_nnz_count_25065_local_32662 = glam_release!(____frontier_24974_alt_25061_nnz_count_25065_local_32662, glam_args)
                        __frontier_24974_use_dense_25156 = glam_release!(__frontier_24974_use_dense_25156, glam_args)
                        ___frontier_24974_alt_25061_stored_25166 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
                        ___frontier_24974_alt_25061_stored_25167 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
                        ___frontier_24974_alt_25061_size_25168 = glam_size(__frontier_24974_alt_25061, 0)
                        ___frontier_24974_alt_25061_size_25169 = glam_size(__frontier_24974_alt_25061, 1)
                        __frontier_24974_use_dense_25156 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24974_to_sparse_25170 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_to_sparse_25170, __frontier_24974_use_dense_25156, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7148d2ce517d48d5ad280d2c5926ba49(___frontier_24974_alt_25061_stored_25166, ___frontier_24974_alt_25061_stored_25167, ___frontier_24974_alt_25061_size_25168, ___frontier_24974_alt_25061_size_25169, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_use_dense_25156, __frontier_24974_to_sparse_25170)
                        ___frontier_24974_alt_25061_size_25168 = glam_release!(___frontier_24974_alt_25061_size_25168, glam_args)
                        ___frontier_24974_alt_25061_size_25169 = glam_release!(___frontier_24974_alt_25061_size_25169, glam_args)
                        ___frontier_24974_alt_25061_stored_25166 = glam_release!(___frontier_24974_alt_25061_stored_25166, glam_args)
                        ___frontier_24974_alt_25061_stored_25167 = glam_release!(___frontier_24974_alt_25061_stored_25167, glam_args)
                        if __frontier_24974_to_sparse_25170[]
                            __frontier_24974_to_sparse_25170 = glam_release!(__frontier_24974_to_sparse_25170, glam_args)
                            _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                            _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25156, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a9b9d8bc2ef4267af1064275ff0901f(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_use_dense_25156, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                        else
                            __frontier_24974_to_sparse_25170 = glam_release!(__frontier_24974_to_sparse_25170, glam_args)
                        end
                    else
                        _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                        _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25156, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_25c979b92e6f4379bdd940f54d1403b3(frontier, G, _unvisited_alt_25013, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25156, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_in_dense_25016, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_24974, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_338b8471b10b4f0da748c0e3923643e8(__frontier_24974_use_dense_25156, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_in_dense_25064)
                    __frontier_24974_use_dense_25156 = glam_release!(__frontier_24974_use_dense_25156, glam_args)
                else
                    _push_pull_condition_24996 = glam_release!(_push_pull_condition_24996, glam_args)
                    ___frontier_24974_alt_25061_size_25172 = glam_size(__frontier_24974_alt_25061, 0)
                    ___frontier_24974_alt_25061_size_25173 = glam_size(__frontier_24974_alt_25061, 1)
                    _frontier_stored_25174 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_25013_stored_25175 = glam_dimension_size(_unvisited_alt_25013, 0)
                    __unvisited_alt_25013_stored_25177 = glam_dimension_size(_unvisited_alt_25013, 1)
                    _frontier_stored_25178 = glam_dimension_size(frontier, 1)
                    __frontier_24974_est_25180 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_24974_use_dense_25171 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25171, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4dccb1d29a7d4b08a27691ecf52d6825(_frontier_stored_25174, __unvisited_alt_25013_stored_25175, __G_T_24985_stored_25176, __unvisited_alt_25013_stored_25177, _frontier_stored_25178, __G_T_24985_stored_25179, ___frontier_24974_alt_25061_size_25172, ___frontier_24974_alt_25061_size_25173, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_est_25180, __frontier_24974_use_dense_25171)
                    ___frontier_24974_alt_25061_size_25172 = glam_release!(___frontier_24974_alt_25061_size_25172, glam_args)
                    ___frontier_24974_alt_25061_size_25173 = glam_release!(___frontier_24974_alt_25061_size_25173, glam_args)
                    __frontier_24974_est_25180 = glam_release!(__frontier_24974_est_25180, glam_args)
                    __unvisited_alt_25013_stored_25175 = glam_release!(__unvisited_alt_25013_stored_25175, glam_args)
                    __unvisited_alt_25013_stored_25177 = glam_release!(__unvisited_alt_25013_stored_25177, glam_args)
                    _frontier_stored_25174 = glam_release!(_frontier_stored_25174, glam_args)
                    _frontier_stored_25178 = glam_release!(_frontier_stored_25178, glam_args)
                    if __frontier_24974_use_dense_25171[]
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
                        __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
                        __frontier_24974_alt_25061 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_24985, 0), ))
                        ___frontier_24974_alt_25061_nnz_count_25065 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_33201 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_24974_alt_25061_nnz_count_25065_local_33308 = Finch.Scalar{0, Int64}(0)
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_24974_alt_25061_nnz_count_25065, ) = kernel_0646453e31e640cf91523c681c4936c3(frontier, _G_T_24985, _unvisited_alt_25013, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, _short_circuit_33201, ____frontier_24974_alt_25061_nnz_count_25065_local_33308, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_24985, 0))
                        ____frontier_24974_alt_25061_nnz_count_25065_local_33308 = glam_release!(____frontier_24974_alt_25061_nnz_count_25065_local_33308, glam_args)
                        __frontier_24974_use_dense_25171 = glam_release!(__frontier_24974_use_dense_25171, glam_args)
                        _short_circuit_33201 = glam_release!(_short_circuit_33201, glam_args)
                        ___frontier_24974_alt_25061_stored_25181 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
                        ___frontier_24974_alt_25061_stored_25182 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
                        ___frontier_24974_alt_25061_size_25183 = glam_size(__frontier_24974_alt_25061, 0)
                        ___frontier_24974_alt_25061_size_25184 = glam_size(__frontier_24974_alt_25061, 1)
                        __frontier_24974_use_dense_25171 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_24974_to_sparse_25185 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_to_sparse_25185, __frontier_24974_use_dense_25171, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7148d2ce517d48d5ad280d2c5926ba49(___frontier_24974_alt_25061_stored_25181, ___frontier_24974_alt_25061_stored_25182, ___frontier_24974_alt_25061_size_25183, ___frontier_24974_alt_25061_size_25184, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_use_dense_25171, __frontier_24974_to_sparse_25185)
                        ___frontier_24974_alt_25061_size_25183 = glam_release!(___frontier_24974_alt_25061_size_25183, glam_args)
                        ___frontier_24974_alt_25061_size_25184 = glam_release!(___frontier_24974_alt_25061_size_25184, glam_args)
                        ___frontier_24974_alt_25061_stored_25181 = glam_release!(___frontier_24974_alt_25061_stored_25181, glam_args)
                        ___frontier_24974_alt_25061_stored_25182 = glam_release!(___frontier_24974_alt_25061_stored_25182, glam_args)
                        if __frontier_24974_to_sparse_25185[]
                            __frontier_24974_to_sparse_25185 = glam_release!(__frontier_24974_to_sparse_25185, glam_args)
                            _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                            _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25171, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a9b9d8bc2ef4267af1064275ff0901f(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_use_dense_25171, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_24974, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                        else
                            __frontier_24974_to_sparse_25185 = glam_release!(__frontier_24974_to_sparse_25185, glam_args)
                        end
                    else
                        _frontier_24974 = glam_release!(_frontier_24974, glam_args)
                        _frontier_24974 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_24985, 0), ))
                        _short_circuit_33311 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25171, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c8f5eb105ec14675b6973b58603f396a(frontier, _G_T_24985, _unvisited_alt_25013, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_use_dense_25171, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_24974, _short_circuit_33311, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_24985, 0))
                        _short_circuit_33311 = glam_release!(_short_circuit_33311, glam_args)
                    end
                    __frontier_24974_in_dense_25064 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_338b8471b10b4f0da748c0e3923643e8(__frontier_24974_use_dense_25171, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_24974_in_dense_25064)
                    __frontier_24974_use_dense_25171 = glam_release!(__frontier_24974_use_dense_25171, glam_args)
                end
            end
        end
        __frontier_alt_24997_size_25003 = glam_size(_frontier_alt_24997, 0)
        __frontier_alt_24997_size_25004 = glam_size(_frontier_alt_24997, 1)
        if __frontier_24974_in_dense_25064[]
            __frontier_24974_stored_25005 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 0)
            __frontier_24974_stored_25006 = glam_nnz(__frontier_24974_alt_25061, ___frontier_24974_alt_25061_nnz_count_25065, 1)
            _frontier_est_25007 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_25002 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dc5f0155085d4fa8b29ebe3c2384c776(__frontier_24974_stored_25005, __frontier_24974_stored_25006, __frontier_alt_24997_size_25003, __frontier_alt_24997_size_25004, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_25007, _frontier_use_dense_25002)
            __frontier_24974_stored_25005 = glam_release!(__frontier_24974_stored_25005, glam_args)
            __frontier_24974_stored_25006 = glam_release!(__frontier_24974_stored_25006, glam_args)
            __frontier_alt_24997_size_25003 = glam_release!(__frontier_alt_24997_size_25003, glam_args)
            __frontier_alt_24997_size_25004 = glam_release!(__frontier_alt_24997_size_25004, glam_args)
            _frontier_est_25007 = glam_release!(_frontier_est_25007, glam_args)
            if _frontier_use_dense_25002[]
                __frontier_alt_24997_nnz_count_25001 = glam_release!(__frontier_alt_24997_nnz_count_25001, glam_args)
                _frontier_alt_24997 = glam_release!(_frontier_alt_24997, glam_args)
                _frontier_alt_24997 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                __frontier_alt_24997_nnz_count_25001 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_24997_nnz_count_25001_local_34058 = Finch.Scalar{0, Int64}(0)
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_24997_nnz_count_25001, ) = kernel_bfd10426a50e4e1289e3307228d442c2(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, ___frontier_alt_24997_nnz_count_25001_local_34058, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                ___frontier_alt_24997_nnz_count_25001_local_34058 = glam_release!(___frontier_alt_24997_nnz_count_25001_local_34058, glam_args)
                _frontier_use_dense_25002 = glam_release!(_frontier_use_dense_25002, glam_args)
                __frontier_alt_24997_stored_25008 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 0)
                __frontier_alt_24997_stored_25009 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 1)
                __frontier_alt_24997_size_25010 = glam_size(_frontier_alt_24997, 0)
                __frontier_alt_24997_size_25011 = glam_size(_frontier_alt_24997, 1)
                _frontier_use_dense_25002 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_25012 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_to_sparse_25012, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_341fef50fe644d1ea915cc8c917647b5(__frontier_alt_24997_stored_25008, __frontier_alt_24997_stored_25009, __frontier_alt_24997_size_25010, __frontier_alt_24997_size_25011, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_25002, _frontier_to_sparse_25012)
                __frontier_alt_24997_size_25010 = glam_release!(__frontier_alt_24997_size_25010, glam_args)
                __frontier_alt_24997_size_25011 = glam_release!(__frontier_alt_24997_size_25011, glam_args)
                __frontier_alt_24997_stored_25008 = glam_release!(__frontier_alt_24997_stored_25008, glam_args)
                __frontier_alt_24997_stored_25009 = glam_release!(__frontier_alt_24997_stored_25009, glam_args)
                if _frontier_to_sparse_25012[]
                    _frontier_to_sparse_25012 = glam_release!(_frontier_to_sparse_25012, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f47c4d36679d48ddabc3e12a40d5c4d6(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
                else
                    _frontier_to_sparse_25012 = glam_release!(_frontier_to_sparse_25012, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1), ))
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f47c4d36679d48ddabc3e12a40d5c4d6(__frontier_24974_alt_25061, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_24974_alt_25061, 0), finch_size(__frontier_24974_alt_25061, 1))
            end
        else
            __frontier_24974_stored_25005 = glam_dimension_size(_frontier_24974, 0)
            __frontier_24974_stored_25006 = glam_dimension_size(_frontier_24974, 1)
            _frontier_est_25007 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_25002 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dc5f0155085d4fa8b29ebe3c2384c776(__frontier_24974_stored_25005, __frontier_24974_stored_25006, __frontier_alt_24997_size_25003, __frontier_alt_24997_size_25004, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_25007, _frontier_use_dense_25002)
            __frontier_24974_stored_25005 = glam_release!(__frontier_24974_stored_25005, glam_args)
            __frontier_24974_stored_25006 = glam_release!(__frontier_24974_stored_25006, glam_args)
            __frontier_alt_24997_size_25003 = glam_release!(__frontier_alt_24997_size_25003, glam_args)
            __frontier_alt_24997_size_25004 = glam_release!(__frontier_alt_24997_size_25004, glam_args)
            _frontier_est_25007 = glam_release!(_frontier_est_25007, glam_args)
            if _frontier_use_dense_25002[]
                __frontier_alt_24997_nnz_count_25001 = glam_release!(__frontier_alt_24997_nnz_count_25001, glam_args)
                _frontier_alt_24997 = glam_release!(_frontier_alt_24997, glam_args)
                _frontier_alt_24997 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_24974, 0), finch_size(_frontier_24974, 1), ))
                __frontier_alt_24997_nnz_count_25001 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_24997_nnz_count_25001_local_34602 = Finch.Scalar{0, Int64}(0)
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_24997_nnz_count_25001, ) = kernel_16e8b45184454ae5be96970fc3de0bd6(_frontier_24974, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, ___frontier_alt_24997_nnz_count_25001_local_34602, finch_size(_frontier_24974, 0), finch_size(_frontier_24974, 1))
                ___frontier_alt_24997_nnz_count_25001_local_34602 = glam_release!(___frontier_alt_24997_nnz_count_25001_local_34602, glam_args)
                _frontier_use_dense_25002 = glam_release!(_frontier_use_dense_25002, glam_args)
                __frontier_alt_24997_stored_25008 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 0)
                __frontier_alt_24997_stored_25009 = glam_nnz(_frontier_alt_24997, __frontier_alt_24997_nnz_count_25001, 1)
                __frontier_alt_24997_size_25010 = glam_size(_frontier_alt_24997, 0)
                __frontier_alt_24997_size_25011 = glam_size(_frontier_alt_24997, 1)
                _frontier_use_dense_25002 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_25012 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_to_sparse_25012, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_341fef50fe644d1ea915cc8c917647b5(__frontier_alt_24997_stored_25008, __frontier_alt_24997_stored_25009, __frontier_alt_24997_size_25010, __frontier_alt_24997_size_25011, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_25002, _frontier_to_sparse_25012)
                __frontier_alt_24997_size_25010 = glam_release!(__frontier_alt_24997_size_25010, glam_args)
                __frontier_alt_24997_size_25011 = glam_release!(__frontier_alt_24997_size_25011, glam_args)
                __frontier_alt_24997_stored_25008 = glam_release!(__frontier_alt_24997_stored_25008, glam_args)
                __frontier_alt_24997_stored_25009 = glam_release!(__frontier_alt_24997_stored_25009, glam_args)
                if _frontier_to_sparse_25012[]
                    _frontier_to_sparse_25012 = glam_release!(_frontier_to_sparse_25012, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1), ))
                    (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_34b0b730bb5a4895964908e39dcad624(_frontier_alt_24997, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1))
                else
                    _frontier_to_sparse_25012 = glam_release!(_frontier_to_sparse_25012, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_24974, 0), finch_size(_frontier_24974, 1), ))
                (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_04dd7017314e43a08f3feaf4c920f33e(_frontier_24974, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_alt_24997, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_24974, 0), finch_size(_frontier_24974, 1))
            end
        end
        _frontier_in_dense_25000 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _frontier_use_dense_25002, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f7442846eb904873aa09181b1dffccbb(_frontier_use_dense_25002, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_25000)
        if _frontier_use_dense_25002[]
            _frontier_use_dense_25002 = glam_release!(_frontier_use_dense_25002, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35035 = Finch.Scalar{false, Bool}(false)
            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_418282841ebe4165a4a50c374128bdad(_frontier_alt_24997, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35035, finch_size(_frontier_alt_24997, 0), finch_size(_frontier_alt_24997, 1))
            _nonempty_local_35035 = glam_release!(_nonempty_local_35035, glam_args)
        else
            _frontier_use_dense_25002 = glam_release!(_frontier_use_dense_25002, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35145 = Finch.Scalar{false, Bool}(false)
            (__G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_891db6d442264bccac59ee28ff730903(frontier, __G_T_24985_stored_24992, __G_T_24985_stored_24993, __G_T_24985_stored_25086, __G_T_24985_stored_25089, __G_T_24985_stored_25116, __G_T_24985_stored_25119, __G_T_24985_stored_25146, __G_T_24985_stored_25149, __G_T_24985_stored_25176, __G_T_24985_stored_25179, __frontier_24974_alt_25061, __frontier_24974_in_dense_25064, _G_T_24985, _G_stored_24989, _G_stored_24990, _G_stored_25072, _G_stored_25073, _G_stored_25102, _G_stored_25103, _G_stored_25132, _G_stored_25133, _G_stored_25162, _G_stored_25163, _frontier_24974, _frontier_alt_24997, _frontier_in_dense_25000, _unvisited_alt_25013, _unvisited_in_dense_25016, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35145, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_35145 = glam_release!(_nonempty_local_35145, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_24974_alt_25061_nnz_count_25065 = glam_release!(___frontier_24974_alt_25061_nnz_count_25065, glam_args)
    __G_T_24985_stored_24992 = glam_release!(__G_T_24985_stored_24992, glam_args)
    __G_T_24985_stored_24993 = glam_release!(__G_T_24985_stored_24993, glam_args)
    __G_T_24985_stored_25086 = glam_release!(__G_T_24985_stored_25086, glam_args)
    __G_T_24985_stored_25089 = glam_release!(__G_T_24985_stored_25089, glam_args)
    __G_T_24985_stored_25116 = glam_release!(__G_T_24985_stored_25116, glam_args)
    __G_T_24985_stored_25119 = glam_release!(__G_T_24985_stored_25119, glam_args)
    __G_T_24985_stored_25146 = glam_release!(__G_T_24985_stored_25146, glam_args)
    __G_T_24985_stored_25149 = glam_release!(__G_T_24985_stored_25149, glam_args)
    __G_T_24985_stored_25176 = glam_release!(__G_T_24985_stored_25176, glam_args)
    __G_T_24985_stored_25179 = glam_release!(__G_T_24985_stored_25179, glam_args)
    __frontier_24974_alt_25061 = glam_release!(__frontier_24974_alt_25061, glam_args)
    __frontier_alt_24997_nnz_count_25001 = glam_release!(__frontier_alt_24997_nnz_count_25001, glam_args)
    _G_T_24985 = glam_release!(_G_T_24985, glam_args)
    _G_stored_24989 = glam_release!(_G_stored_24989, glam_args)
    _G_stored_24990 = glam_release!(_G_stored_24990, glam_args)
    _G_stored_25072 = glam_release!(_G_stored_25072, glam_args)
    _G_stored_25073 = glam_release!(_G_stored_25073, glam_args)
    _G_stored_25102 = glam_release!(_G_stored_25102, glam_args)
    _G_stored_25103 = glam_release!(_G_stored_25103, glam_args)
    _G_stored_25132 = glam_release!(_G_stored_25132, glam_args)
    _G_stored_25133 = glam_release!(_G_stored_25133, glam_args)
    _G_stored_25162 = glam_release!(_G_stored_25162, glam_args)
    _G_stored_25163 = glam_release!(_G_stored_25163, glam_args)
    _frontier_24974 = glam_release!(_frontier_24974, glam_args)
    _frontier_alt_24997 = glam_release!(_frontier_alt_24997, glam_args)
    _unvisited_alt_25013 = glam_release!(_unvisited_alt_25013, glam_args)
    _unvisited_nnz_count_25017 = glam_release!(_unvisited_nnz_count_25017, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_25000[]
        _frontier_in_dense_25000 = glam_release!(_frontier_in_dense_25000, glam_args)
    else
        _frontier_in_dense_25000 = glam_release!(_frontier_in_dense_25000, glam_args)
    end
    _unvisited_in_alt_25060 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_24974_in_dense_25064, _unvisited_in_alt_25060, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_05c23ac960bf476988ad1d06bd348aa6(_unvisited_in_dense_25016, __frontier_24974_in_dense_25064, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_25060)
    _unvisited_in_dense_25016 = glam_release!(_unvisited_in_dense_25016, glam_args)
    if _unvisited_in_alt_25060[]
        _unvisited_in_alt_25060 = glam_release!(_unvisited_in_alt_25060, glam_args)
    else
        _unvisited_in_alt_25060 = glam_release!(_unvisited_in_alt_25060, glam_args)
    end
    if __frontier_24974_in_dense_25064[]
        __frontier_24974_in_dense_25064 = glam_release!(__frontier_24974_in_dense_25064, glam_args)
    else
        __frontier_24974_in_dense_25064 = glam_release!(__frontier_24974_in_dense_25064, glam_args)
    end
    _condition_24982 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_24982, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3c0b161e3de142839007e8d79404a60f(bc_update, d, G, H, W, nS0, paths, upd, _condition_24982, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_25187 = glam_size(W, 0)
    _init_arg_25188 = glam_size(W, 1)
    _W_alt_25186 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25187[]) * Int(_init_arg_25188[]))), Int(_init_arg_25188[])), Int(_init_arg_25187[])))
    _init_arg_25187 = glam_release!(_init_arg_25187, glam_args)
    _init_arg_25188 = glam_release!(_init_arg_25188, glam_args)
    __W_alt_25186_nnz_count_25190 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_25186_nnz_count_25190 = glam_release!(__W_alt_25186_nnz_count_25190, glam_args)
    _W_in_dense_25189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_25186, _W_in_dense_25189, _condition_24982, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0aba5db60bf8413badbcb1ea7a59f855(_W_alt_25186, _condition_24982, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_25189)
    _init_arg_25203 = glam_size(upd, 0)
    _init_arg_25204 = glam_size(upd, 1)
    _upd_alt_25202 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_25203[]) * Int(_init_arg_25204[]))), Int(_init_arg_25204[])), Int(_init_arg_25203[])))
    _init_arg_25203 = glam_release!(_init_arg_25203, glam_args)
    _init_arg_25204 = glam_release!(_init_arg_25204, glam_args)
    __upd_alt_25202_nnz_count_25206 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_25202_nnz_count_25206 = glam_release!(__upd_alt_25202_nnz_count_25206, glam_args)
    _upd_in_dense_25205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_25186, _W_in_dense_25189, _condition_24982, _upd_alt_25202, _upd_in_dense_25205, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e45e712aee9c4eb8b4d9086b1fd808bb(_W_alt_25186, _W_in_dense_25189, _condition_24982, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_25205)
    while _condition_24982[]
        _condition_24982 = glam_release!(_condition_24982, glam_args)
        _H_size_24969 = glam_size(H, 1)
        _W_in_dense_25189 = glam_release!(_W_in_dense_25189, glam_args)
        _upd_in_dense_25205 = glam_release!(_upd_in_dense_25205, glam_args)
        _H_size_24970 = glam_size(H, 2)
        _H_slice_24968 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_24970[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_24969[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_24969[])))
        _init_arg_24983 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_24983_local_35345 = Finch.Scalar{0, Int64}(0)
        (_H_size_24969, _H_size_24970, _H_slice_24968, _W_alt_25186, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9fda4140849844378d4ba7940a7d7bb2(d, _H_slice_24968, H, _H_size_24969, _H_size_24970, _W_alt_25186, _upd_alt_25202, G, W, bc_update, nS0, paths, upd, _init_arg_24983, __init_arg_24983_local_35345, finch_size(H, 1), finch_size(H, 2))
        __init_arg_24983_local_35345 = glam_release!(__init_arg_24983_local_35345, glam_args)
        _init_arg_24983 = glam_release!(_init_arg_24983, glam_args)
        __W_alt_25186_size_25192 = glam_size(_W_alt_25186, 0)
        __W_alt_25186_size_25193 = glam_size(_W_alt_25186, 1)
        __H_slice_24968_stored_25194 = glam_dimension_size(_H_slice_24968, 0)
        __H_slice_24968_stored_25195 = glam_dimension_size(_H_slice_24968, 1)
        _W_est_25196 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_25191 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_24969, _H_size_24970, _H_slice_24968, _W_alt_25186, _W_use_dense_25191, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_bdf1d23935f246eb9195a6006eace93a(__H_slice_24968_stored_25194, __H_slice_24968_stored_25195, __W_alt_25186_size_25192, __W_alt_25186_size_25193, _H_size_24969, _H_size_24970, _H_slice_24968, _W_alt_25186, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _W_est_25196, _W_use_dense_25191)
        __H_slice_24968_stored_25194 = glam_release!(__H_slice_24968_stored_25194, glam_args)
        __H_slice_24968_stored_25195 = glam_release!(__H_slice_24968_stored_25195, glam_args)
        __W_alt_25186_size_25192 = glam_release!(__W_alt_25186_size_25192, glam_args)
        __W_alt_25186_size_25193 = glam_release!(__W_alt_25186_size_25193, glam_args)
        _W_est_25196 = glam_release!(_W_est_25196, glam_args)
        if _W_use_dense_25191[]
            _W_alt_25186 = glam_release!(_W_alt_25186, glam_args)
            _W_alt_25186 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24968, 0), finch_size(_H_slice_24968, 1), ))
            __W_alt_25186_nnz_count_25190 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_25186_nnz_count_25190_local_35454 = Finch.Scalar{0, Int64}(0)
            (_H_size_24969, _H_size_24970, _W_alt_25186, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_25186_nnz_count_25190, ) = kernel_03dc5f73e3ad4b41bdfa47c054be8c49(_H_slice_24968, bc_update, paths, _H_size_24969, _H_size_24970, _upd_alt_25202, G, H, W, d, nS0, upd, _W_alt_25186, __W_alt_25186_nnz_count_25190, ___W_alt_25186_nnz_count_25190_local_35454, finch_size(_H_slice_24968, 0), finch_size(_H_slice_24968, 1))
            ___W_alt_25186_nnz_count_25190_local_35454 = glam_release!(___W_alt_25186_nnz_count_25190_local_35454, glam_args)
            _H_slice_24968 = glam_release!(_H_slice_24968, glam_args)
            _W_use_dense_25191 = glam_release!(_W_use_dense_25191, glam_args)
            __W_alt_25186_stored_25197 = glam_nnz(_W_alt_25186, __W_alt_25186_nnz_count_25190, 0)
            __W_alt_25186_stored_25198 = glam_nnz(_W_alt_25186, __W_alt_25186_nnz_count_25190, 1)
            __W_alt_25186_nnz_count_25190 = glam_release!(__W_alt_25186_nnz_count_25190, glam_args)
            __W_alt_25186_size_25199 = glam_size(_W_alt_25186, 0)
            __W_alt_25186_size_25200 = glam_size(_W_alt_25186, 1)
            _W_use_dense_25191 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_25201 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_24969, _H_size_24970, _W_alt_25186, _W_to_sparse_25201, _W_use_dense_25191, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_933fd71ba825499bae80d6e743c87c08(__W_alt_25186_stored_25197, __W_alt_25186_stored_25198, __W_alt_25186_size_25199, __W_alt_25186_size_25200, _H_size_24969, _H_size_24970, _W_alt_25186, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_25191, _W_to_sparse_25201)
            __W_alt_25186_size_25199 = glam_release!(__W_alt_25186_size_25199, glam_args)
            __W_alt_25186_size_25200 = glam_release!(__W_alt_25186_size_25200, glam_args)
            __W_alt_25186_stored_25197 = glam_release!(__W_alt_25186_stored_25197, glam_args)
            __W_alt_25186_stored_25198 = glam_release!(__W_alt_25186_stored_25198, glam_args)
            if _W_to_sparse_25201[]
                _W_to_sparse_25201 = glam_release!(_W_to_sparse_25201, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_25186, 0), finch_size(_W_alt_25186, 1), ))
                (_H_size_24969, _H_size_24970, _W_alt_25186, _W_use_dense_25191, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_aec26206ac35422c925559005434203e(_W_alt_25186, _H_size_24969, _H_size_24970, _W_use_dense_25191, _upd_alt_25202, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_25186, 0), finch_size(_W_alt_25186, 1))
            else
                _W_to_sparse_25201 = glam_release!(_W_to_sparse_25201, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24968, 0), finch_size(_H_slice_24968, 1), ))
            (_H_size_24969, _H_size_24970, _W_alt_25186, _W_use_dense_25191, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_369e20b62da049d5b885798ef7624456(_H_slice_24968, bc_update, paths, _H_size_24969, _H_size_24970, _W_alt_25186, _W_use_dense_25191, _upd_alt_25202, G, H, d, nS0, upd, W, finch_size(_H_slice_24968, 0), finch_size(_H_slice_24968, 1))
            _H_slice_24968 = glam_release!(_H_slice_24968, glam_args)
        end
        _W_in_dense_25189 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_24969, _H_size_24970, _W_alt_25186, _W_in_dense_25189, _W_use_dense_25191, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_64e359a316ae467e919b962723329c5e(_W_use_dense_25191, _H_size_24969, _H_size_24970, _W_alt_25186, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_25189)
        _H_slice_24971 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_24970[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_24969[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_24969[])))
        _H_size_24969 = glam_release!(_H_size_24969, glam_args)
        _H_size_24970 = glam_release!(_H_size_24970, glam_args)
        _init_arg_24984 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_24984_local_35698 = Finch.Scalar{0, Int64}(0)
        (_H_slice_24971, _W_alt_25186, _W_in_dense_25189, _W_use_dense_25191, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_198c47945f6848c9985538ae9e749178(d, _H_slice_24971, H, _W_alt_25186, _W_in_dense_25189, _W_use_dense_25191, _upd_alt_25202, G, W, bc_update, nS0, paths, upd, _init_arg_24984, __init_arg_24984_local_35698, finch_size(H, 1), finch_size(H, 2))
        __init_arg_24984_local_35698 = glam_release!(__init_arg_24984_local_35698, glam_args)
        _init_arg_24984 = glam_release!(_init_arg_24984, glam_args)
        if _W_use_dense_25191[]
            _W_use_dense_25191 = glam_release!(_W_use_dense_25191, glam_args)
            __upd_alt_25202_size_25208 = glam_size(_upd_alt_25202, 0)
            __upd_alt_25202_size_25209 = glam_size(_upd_alt_25202, 1)
            __H_slice_24971_stored_25210 = glam_dimension_size(_H_slice_24971, 0)
            __H_slice_24971_stored_25211 = glam_dimension_size(_H_slice_24971, 1)
            _upd_est_25212 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_25207 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_24971, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_use_dense_25207, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_eb74757166f84b358c97fffb453167d3(__H_slice_24971_stored_25210, __H_slice_24971_stored_25211, __upd_alt_25202_size_25208, __upd_alt_25202_size_25209, _H_slice_24971, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_25212, _upd_use_dense_25207)
            __H_slice_24971_stored_25210 = glam_release!(__H_slice_24971_stored_25210, glam_args)
            __H_slice_24971_stored_25211 = glam_release!(__H_slice_24971_stored_25211, glam_args)
            __upd_alt_25202_size_25208 = glam_release!(__upd_alt_25202_size_25208, glam_args)
            __upd_alt_25202_size_25209 = glam_release!(__upd_alt_25202_size_25209, glam_args)
            _upd_est_25212 = glam_release!(_upd_est_25212, glam_args)
            if _upd_use_dense_25207[]
                _upd_alt_25202 = glam_release!(_upd_alt_25202, glam_args)
                _upd_alt_25202 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24971, 0), finch_size(_H_slice_24971, 1), ))
                __upd_alt_25202_nnz_count_25206 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_25202_nnz_count_25206_local_35806 = Finch.Scalar{0, Int64}(0)
                (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_25202_nnz_count_25206, ) = kernel_68a98bbd7e4d461ebcfca8ad69aa47e4(_H_slice_24971, G, _W_alt_25186, _W_in_dense_25189, H, W, bc_update, d, nS0, paths, upd, _upd_alt_25202, __upd_alt_25202_nnz_count_25206, ___upd_alt_25202_nnz_count_25206_local_35806, finch_size(_H_slice_24971, 0), finch_size(_H_slice_24971, 1), finch_size(G, 1))
                ___upd_alt_25202_nnz_count_25206_local_35806 = glam_release!(___upd_alt_25202_nnz_count_25206_local_35806, glam_args)
                _H_slice_24971 = glam_release!(_H_slice_24971, glam_args)
                _upd_use_dense_25207 = glam_release!(_upd_use_dense_25207, glam_args)
                __upd_alt_25202_stored_25213 = glam_nnz(_upd_alt_25202, __upd_alt_25202_nnz_count_25206, 0)
                __upd_alt_25202_stored_25214 = glam_nnz(_upd_alt_25202, __upd_alt_25202_nnz_count_25206, 1)
                __upd_alt_25202_nnz_count_25206 = glam_release!(__upd_alt_25202_nnz_count_25206, glam_args)
                __upd_alt_25202_size_25215 = glam_size(_upd_alt_25202, 0)
                __upd_alt_25202_size_25216 = glam_size(_upd_alt_25202, 1)
                _upd_use_dense_25207 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_25217 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_to_sparse_25217, _upd_use_dense_25207, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c2faab9eaf074a57b3ccb365d04c9971(__upd_alt_25202_stored_25213, __upd_alt_25202_stored_25214, __upd_alt_25202_size_25215, __upd_alt_25202_size_25216, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_25207, _upd_to_sparse_25217)
                __upd_alt_25202_size_25215 = glam_release!(__upd_alt_25202_size_25215, glam_args)
                __upd_alt_25202_size_25216 = glam_release!(__upd_alt_25202_size_25216, glam_args)
                __upd_alt_25202_stored_25213 = glam_release!(__upd_alt_25202_stored_25213, glam_args)
                __upd_alt_25202_stored_25214 = glam_release!(__upd_alt_25202_stored_25214, glam_args)
                if _upd_to_sparse_25217[]
                    _upd_to_sparse_25217 = glam_release!(_upd_to_sparse_25217, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_25202, 0), finch_size(_upd_alt_25202, 1), ))
                    (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_use_dense_25207, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d0b11a1fcf2f4af7a8988e5372dc3a5b(_upd_alt_25202, _W_alt_25186, _W_in_dense_25189, _upd_use_dense_25207, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_25202, 0), finch_size(_upd_alt_25202, 1))
                else
                    _upd_to_sparse_25217 = glam_release!(_upd_to_sparse_25217, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24971, 0), finch_size(_H_slice_24971, 1), ))
                (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_use_dense_25207, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_324d911cae2244848fba21b486dec6cb(_H_slice_24971, G, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_use_dense_25207, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_24971, 0), finch_size(_H_slice_24971, 1), finch_size(G, 1))
                _H_slice_24971 = glam_release!(_H_slice_24971, glam_args)
            end
            _upd_in_dense_25205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_in_dense_25205, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_daeb0228cdb84fc48a58b1b71cb05189(_upd_use_dense_25207, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_25205)
            _upd_use_dense_25207 = glam_release!(_upd_use_dense_25207, glam_args)
        else
            _W_use_dense_25191 = glam_release!(_W_use_dense_25191, glam_args)
            __upd_alt_25202_size_25219 = glam_size(_upd_alt_25202, 0)
            __upd_alt_25202_size_25220 = glam_size(_upd_alt_25202, 1)
            __H_slice_24971_stored_25221 = glam_dimension_size(_H_slice_24971, 0)
            __H_slice_24971_stored_25222 = glam_dimension_size(_H_slice_24971, 1)
            _upd_est_25223 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_25218 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_24971, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_use_dense_25218, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_eb74757166f84b358c97fffb453167d3(__H_slice_24971_stored_25221, __H_slice_24971_stored_25222, __upd_alt_25202_size_25219, __upd_alt_25202_size_25220, _H_slice_24971, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_25223, _upd_use_dense_25218)
            __H_slice_24971_stored_25221 = glam_release!(__H_slice_24971_stored_25221, glam_args)
            __H_slice_24971_stored_25222 = glam_release!(__H_slice_24971_stored_25222, glam_args)
            __upd_alt_25202_size_25219 = glam_release!(__upd_alt_25202_size_25219, glam_args)
            __upd_alt_25202_size_25220 = glam_release!(__upd_alt_25202_size_25220, glam_args)
            _upd_est_25223 = glam_release!(_upd_est_25223, glam_args)
            if _upd_use_dense_25218[]
                _upd_alt_25202 = glam_release!(_upd_alt_25202, glam_args)
                _upd_alt_25202 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_24971, 0), finch_size(_H_slice_24971, 1), ))
                __upd_alt_25202_nnz_count_25206 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_25202_nnz_count_25206_local_36099 = Finch.Scalar{0, Int64}(0)
                (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_25202_nnz_count_25206, ) = kernel_0ebb19bad0eb436bb732997bc3425182(_H_slice_24971, G, W, _W_alt_25186, _W_in_dense_25189, H, bc_update, d, nS0, paths, upd, _upd_alt_25202, __upd_alt_25202_nnz_count_25206, ___upd_alt_25202_nnz_count_25206_local_36099, finch_size(_H_slice_24971, 0), finch_size(_H_slice_24971, 1), finch_size(G, 1))
                ___upd_alt_25202_nnz_count_25206_local_36099 = glam_release!(___upd_alt_25202_nnz_count_25206_local_36099, glam_args)
                _H_slice_24971 = glam_release!(_H_slice_24971, glam_args)
                _upd_use_dense_25218 = glam_release!(_upd_use_dense_25218, glam_args)
                __upd_alt_25202_stored_25224 = glam_nnz(_upd_alt_25202, __upd_alt_25202_nnz_count_25206, 0)
                __upd_alt_25202_stored_25225 = glam_nnz(_upd_alt_25202, __upd_alt_25202_nnz_count_25206, 1)
                __upd_alt_25202_nnz_count_25206 = glam_release!(__upd_alt_25202_nnz_count_25206, glam_args)
                __upd_alt_25202_size_25226 = glam_size(_upd_alt_25202, 0)
                __upd_alt_25202_size_25227 = glam_size(_upd_alt_25202, 1)
                _upd_use_dense_25218 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_25228 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_to_sparse_25228, _upd_use_dense_25218, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c2faab9eaf074a57b3ccb365d04c9971(__upd_alt_25202_stored_25224, __upd_alt_25202_stored_25225, __upd_alt_25202_size_25226, __upd_alt_25202_size_25227, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_25218, _upd_to_sparse_25228)
                __upd_alt_25202_size_25226 = glam_release!(__upd_alt_25202_size_25226, glam_args)
                __upd_alt_25202_size_25227 = glam_release!(__upd_alt_25202_size_25227, glam_args)
                __upd_alt_25202_stored_25224 = glam_release!(__upd_alt_25202_stored_25224, glam_args)
                __upd_alt_25202_stored_25225 = glam_release!(__upd_alt_25202_stored_25225, glam_args)
                if _upd_to_sparse_25228[]
                    _upd_to_sparse_25228 = glam_release!(_upd_to_sparse_25228, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_25202, 0), finch_size(_upd_alt_25202, 1), ))
                    (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_use_dense_25218, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_d0b11a1fcf2f4af7a8988e5372dc3a5b(_upd_alt_25202, _W_alt_25186, _W_in_dense_25189, _upd_use_dense_25218, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_25202, 0), finch_size(_upd_alt_25202, 1))
                else
                    _upd_to_sparse_25228 = glam_release!(_upd_to_sparse_25228, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_24971, 0), finch_size(_H_slice_24971, 1), ))
                (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_use_dense_25218, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f921b304e07847c7be03235689c816b3(_H_slice_24971, G, W, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_use_dense_25218, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_24971, 0), finch_size(_H_slice_24971, 1), finch_size(G, 1))
                _H_slice_24971 = glam_release!(_H_slice_24971, glam_args)
            end
            _upd_in_dense_25205 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_in_dense_25205, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_daeb0228cdb84fc48a58b1b71cb05189(_upd_use_dense_25218, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_25205)
            _upd_use_dense_25218 = glam_release!(_upd_use_dense_25218, glam_args)
        end
        if _upd_in_dense_25205[]
            (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_in_dense_25205, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a22cbee4370544e9bf383fa0e314296c(bc_update, _upd_alt_25202, paths, _W_alt_25186, _W_in_dense_25189, _upd_in_dense_25205, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_in_dense_25205, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c9e26a0563d548ed9893ed2fb30da450(bc_update, upd, paths, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_in_dense_25205, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_24979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_24982 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_25186, _W_in_dense_25189, _condition_24982, _upd_alt_25202, _upd_in_dense_25205, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_51224bfe55cc4ebf876e1de426f18146(d, _W_alt_25186, _W_in_dense_25189, _upd_alt_25202, _upd_in_dense_25205, G, H, W, bc_update, nS0, paths, upd, _d_24979, _condition_24982)
    end
    _condition_24982 = glam_release!(_condition_24982, glam_args)
    _W_alt_25186 = glam_release!(_W_alt_25186, glam_args)
    _upd_alt_25202 = glam_release!(_upd_alt_25202, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_25189[]
        _W_in_dense_25189 = glam_release!(_W_in_dense_25189, glam_args)
    else
        _W_in_dense_25189 = glam_release!(_W_in_dense_25189, glam_args)
    end
    if _upd_in_dense_25205[]
        _upd_in_dense_25205 = glam_release!(_upd_in_dense_25205, glam_args)
    else
        _upd_in_dense_25205 = glam_release!(_upd_in_dense_25205, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_24977 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_36433 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_f78a79c54982404abcd9f056c33900a0(bc_update, nS0, centrality, _centrality_24977, _nS0_local_36433, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_36433 = glam_release!(_nS0_local_36433, glam_args)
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
