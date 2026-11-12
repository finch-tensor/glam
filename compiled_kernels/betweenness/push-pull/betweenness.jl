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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#36939 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#36939_local#37202 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#36939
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
    Finch.@finch_kernel function kernel_7e734a1a3ebf49d9b79e78e8731c9913(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#36922 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, #G_T#36906, #G_stored#36911, #frontier#36895, #frontier_alt#36919, #frontier_in_dense#36922, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c858eb9d14e74b15b46b6b96e8bd497e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 2
# arguments: ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#36922 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, #G_T#36906, #G_stored#36911, #frontier#36895, #frontier_alt#36919, #frontier_in_dense#36922, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c93530d144de47e987fe59d75ea48ac5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 3
# arguments: ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#36922 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #frontier#36895, #frontier_alt#36919, #frontier_in_dense#36922, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a744208484a44c649530dbd97631dbc8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#36922 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_in_dense#36922, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7e50148db8d0463b85782cb64a0cdaa5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#36902 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#36902_local#37560 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f7f4677554544bfab5bc852afbbbabeb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#36943 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36944 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#36941 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#36942 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#36945 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_89677c68232f4ce8bccdebdbacd5ba26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#36939 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#37821 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#37821_local#37907 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#36939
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
    Finch.@finch_kernel function kernel_a1d75b414899480f9732a9bd1949bcd4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#36946 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36947 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#36948 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#36949 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#36950 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_to_sparse#36950, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_01e5494240934e8299e8b923c3d446b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7d283bf3a79942c9a6e664db873fd865(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7638ba5b283b4cf8af03a7b781754f4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#36935_stored#36953 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#36935_stored#36954 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#36951 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#36952 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#36955 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_89677c68232f4ce8bccdebdbacd5ba26

# block kernel 12
# arguments: #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#36939 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#36939_local#38331 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#36939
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
    Finch.@finch_kernel function kernel_d3538a8f58e844d0923238aa327f01c1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#36956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#36958 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#36959 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#36960 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_to_sparse#36960, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_01e5494240934e8299e8b923c3d446b4

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7d283bf3a79942c9a6e664db873fd865

# block kernel 15
# arguments: #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_59d1cea15aac45e1b583967763d1cd77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#36940 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, #unvisited_use_dense#36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_eac2c562b6df4ee4849fc4546d09cbbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 17
# arguments: #frontier_stored#36907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#36909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#36910 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_size#36913 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#36915 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#36916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#36917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#36918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #push_pull_condition#36918, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_82a305bb872f4a21a1eae59dea442086(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 18
# arguments: ##frontier_alt#36919_size#36991 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#36992 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_size#36993 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#36994 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36996 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#36989 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#36990 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_est#36997 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#36988 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#36988, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_9280d644eb4a4115904acc5276b3cebc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 19
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#36895_alt#36983_nnz_count#36987 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#36895_alt#36983_nnz_count#36987_local#38867 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#36895_alt#36983_nnz_count#36987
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
    Finch.@finch_kernel function kernel_5cb09ef06b55459a970bb01e7b602d21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#36895_alt#36983_stored#36998 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_stored#36999 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37000 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37001 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#36988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_to_sparse#37002 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_to_sparse#37002, ##frontier#36895_use_dense#36988, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8e795ea32398494daccfafb4bbc78087(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

# block kernel 21
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#36988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#36988, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b07e8823f61b48d19d25a94c461fd064(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#36988 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#36988, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_efeb4847e0414e329809101d00910489(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#36895_use_dense#36988 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 24
# arguments: ##frontier_alt#36919_size#37006 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#37007 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_size#37008 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#37009 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_size#37010 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37004 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37005 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_est#37012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37003 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37003, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_dcdbbf7e72d34271bc9aff2c05ad8dab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 25
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#36895_alt#36983_nnz_count#36987 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#39308 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#36895_alt#36983_nnz_count#36987_local#39395 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#36895_alt#36983_nnz_count#36987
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
    Finch.@finch_kernel function kernel_2f713a32adb049ff89636a3c1a0a4430(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#36895_alt#36983_stored#37013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_stored#37014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37015 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37016 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_to_sparse#37017 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_to_sparse#37017, ##frontier#36895_use_dense#37003, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8e795ea32398494daccfafb4bbc78087

# block kernel 27
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37003 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37003, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b07e8823f61b48d19d25a94c461fd064

# block kernel 28
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37003 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#39398 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37003, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6f71eb24132343218f156a6e91173e18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#36895_use_dense#37003 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_12e9a8ecc7ae45f5b3fa925350be0eaa

# block kernel 30
# arguments: #frontier_stored#36907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#36909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#36910 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_size#36913 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#36915 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#36916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#36917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#36918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #push_pull_condition#36918, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_82a305bb872f4a21a1eae59dea442086

# block kernel 31
# arguments: ##frontier_alt#36919_size#37021 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#36935_size#37022 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#36919_size#37023 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#37024 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#36935_stored#37026 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37019 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37020 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_est#37027 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37018 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37018, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_59e20d0ac77542c89319bb8c573d0553(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 32
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#36895_alt#36983_nnz_count#36987 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#36895_alt#36983_nnz_count#36987_local#40024 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#36895_alt#36983_nnz_count#36987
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
    Finch.@finch_kernel function kernel_172a8c6a6b1e4017b353ff0fbf1ee21f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#36895_alt#36983_stored#37028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_stored#37029 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37030 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37031 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37018 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_to_sparse#37032 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_to_sparse#37032, ##frontier#36895_use_dense#37018, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8e795ea32398494daccfafb4bbc78087

# block kernel 34
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37018 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37018, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b07e8823f61b48d19d25a94c461fd064

# block kernel 35
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37018 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37018, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1042f85df0b2466c9be0224bcbb77251(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#36895_use_dense#37018 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_12e9a8ecc7ae45f5b3fa925350be0eaa

# block kernel 37
# arguments: ##frontier_alt#36919_size#37036 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#36935_size#37037 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_size#37038 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#36935_stored#37039 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_size#37040 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37034 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37035 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_est#37042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37033 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37033, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a31bfe04927b489da063a9750035a26e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 38
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#36895_alt#36983_nnz_count#36987 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#40465 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#36895_alt#36983_nnz_count#36987_local#40552 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#36895_alt#36983_nnz_count#36987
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
    Finch.@finch_kernel function kernel_19aa862b377642df8fbf63d5c43cba89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#36895_alt#36983_stored#37043 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_stored#37044 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37045 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37046 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37033 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_to_sparse#37047 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_to_sparse#37047, ##frontier#36895_use_dense#37033, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8e795ea32398494daccfafb4bbc78087

# block kernel 40
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37033 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37033, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b07e8823f61b48d19d25a94c461fd064

# block kernel 41
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37033 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#40555 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37033, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_543a3f811c2a453681c353b49652acfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#36895_use_dense#37033 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_12e9a8ecc7ae45f5b3fa925350be0eaa

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#36902 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#36902_local#37648 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d325f3263daf447fb2469919729ddcae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#36964 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36965 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#36962 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#36963 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#36966 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_89677c68232f4ce8bccdebdbacd5ba26

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#36939 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#41069 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#41069_local#41155 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#36939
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
    Finch.@finch_kernel function kernel_716414fd93ad46a795d37473e75a5836(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#36967 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#36969 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#36970 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#36971 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_to_sparse#36971, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_01e5494240934e8299e8b923c3d446b4

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7d283bf3a79942c9a6e664db873fd865

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1b0b04d6773f4be18aa03a35ee60344f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#36935_stored#36974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#36935_stored#36975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#36972 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#36973 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#36976 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_89677c68232f4ce8bccdebdbacd5ba26

# block kernel 50
# arguments: #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#36939 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#36939_local#41579 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#36939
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
    Finch.@finch_kernel function kernel_f85d610b42664e1c8726f8595a68b87f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#36977 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36978 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#36979 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#36980 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#36981 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_to_sparse#36981, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_01e5494240934e8299e8b923c3d446b4

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_7d283bf3a79942c9a6e664db873fd865

# block kernel 53
# arguments: #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f2115cd8b3774c31a685e5e6d87fb47d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21,v1,v22,v23,v24,v25
    end
end)

# block kernel 54
# arguments: #unvisited_use_dense#36961 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, #unvisited_use_dense#36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_eac2c562b6df4ee4849fc4546d09cbbe

# block kernel 55
# arguments: #frontier_stored#36907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#36909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#36910 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_size#36913 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#36915 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#36916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#36917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#36918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #push_pull_condition#36918, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_82a305bb872f4a21a1eae59dea442086

# block kernel 56
# arguments: #frontier_stored#37051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#37052 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#37053 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#37054 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#37056 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37049 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37050 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_est#37057 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37048 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37048, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_39e3fd8e0a55488cb521dfb3eedc66df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#36895_alt#36983_nnz_count#36987 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#36895_alt#36983_nnz_count#36987_local#42115 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#36895_alt#36983_nnz_count#36987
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
    Finch.@finch_kernel function kernel_2ce21cb898b8477bbe66a6ce81cb1c36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#36895_alt#36983_stored#37058 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_stored#37059 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37060 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37061 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37048 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_to_sparse#37062 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_to_sparse#37062, ##frontier#36895_use_dense#37048, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8e795ea32398494daccfafb4bbc78087

# block kernel 59
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37048 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37048, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b07e8823f61b48d19d25a94c461fd064

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37048 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37048, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7cdeae464c2b4218be2a2e049cb90253(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#36895_use_dense#37048 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_12e9a8ecc7ae45f5b3fa925350be0eaa

# block kernel 62
# arguments: #frontier_stored#37066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#37067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_size#37068 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#37069 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#37070 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#37072 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37064 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37065 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_est#37073 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37063 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37063, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_69e48e4ff9a04e738c3b9e42ccd26205(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#36895_alt#36983_nnz_count#36987 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#42558 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#36895_alt#36983_nnz_count#36987_local#42645 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#36895_alt#36983_nnz_count#36987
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
    Finch.@finch_kernel function kernel_e5dd24d3a4934a5f8a093c7d6be9223c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#36895_alt#36983_stored#37074 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_stored#37075 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37076 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37077 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_to_sparse#37078 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_to_sparse#37078, ##frontier#36895_use_dense#37063, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8e795ea32398494daccfafb4bbc78087

# block kernel 65
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37063 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37063, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b07e8823f61b48d19d25a94c461fd064

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37063 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#42648 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37063, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e8e40c7bf0fd4c0da96a6d7a4aa4042b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#36895_use_dense#37063 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_12e9a8ecc7ae45f5b3fa925350be0eaa

# block kernel 68
# arguments: #frontier_stored#36907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#36909 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#36910 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#36912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_size#36913 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#36915 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#36916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#36917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#36918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #push_pull_condition#36918, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_82a305bb872f4a21a1eae59dea442086

# block kernel 69
# arguments: #frontier_stored#37082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#36935_size#37083 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#37084 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#37085 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#36935_stored#37087 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37080 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37081 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_est#37088 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37079 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37079, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e9ea2e5d971b4056b95d40b1784b77f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#36895_alt#36983_nnz_count#36987 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#36895_alt#36983_nnz_count#36987_local#43274 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#36895_alt#36983_nnz_count#36987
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
    Finch.@finch_kernel function kernel_a1a188f446cc485e9d393c7497094851(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#36895_alt#36983_stored#37089 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_stored#37090 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37091 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37092 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37079 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_to_sparse#37093 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_to_sparse#37093, ##frontier#36895_use_dense#37079, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8e795ea32398494daccfafb4bbc78087

# block kernel 72
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37079 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37079, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b07e8823f61b48d19d25a94c461fd064

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37079 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37079, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_89ed919f31b2450ba628bcbdb9a72a11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#36895_use_dense#37079 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_12e9a8ecc7ae45f5b3fa925350be0eaa

# block kernel 75
# arguments: #frontier_stored#37097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#36935_size#37098 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_size#37099 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#36935_stored#37100 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#37101 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#37103 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37095 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37096 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_est#37104 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37094 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37094, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e13c64363bc6421ba04a3862d71adc6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#36895_alt#36983_nnz_count#36987 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#43717 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#36895_alt#36983_nnz_count#36987_local#43804 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#36895_alt#36983_nnz_count#36987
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
    Finch.@finch_kernel function kernel_def41c49acc347c49a17f946fcf1d4c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#36895_alt#36983_stored#37105 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_stored#37106 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#36895_alt#36983_size#37107 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#36895_alt#36983_size#37108 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37094 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_to_sparse#37109 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_to_sparse#37109, ##frontier#36895_use_dense#37094, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8e795ea32398494daccfafb4bbc78087

# block kernel 78
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_use_dense#37094 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37094, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b07e8823f61b48d19d25a94c461fd064

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_use_dense#37094 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#43807 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_use_dense#37094, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_856729106b9941bc933c06dd6fc2fc67(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#36895_use_dense#37094 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_12e9a8ecc7ae45f5b3fa925350be0eaa

# block kernel 81
# arguments: ##frontier#36895_stored#36927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_stored#36928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_size#36925 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#36919_size#36926 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#36929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_016b437f5b4d49a58e4892370b6e550e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 82
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#36919_nnz_count#36923 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#36919_nnz_count#36923_local#44414 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#36919_nnz_count#36923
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
    Finch.@finch_kernel function kernel_602d8ad55a824af3a853458826304cbc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#36919_stored#36930 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_stored#36931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_size#36932 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#36919_size#36933 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#36934 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_to_sparse#36934, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_699b469aae794c96a30224e8b12c162f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 84
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6932a4e5ac56419783041674e858b9a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_6932a4e5ac56419783041674e858b9a4

# block kernel 86
# arguments: ##frontier#36895_stored#36927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_stored#36928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_size#36925 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#36919_size#36926 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#36929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_016b437f5b4d49a58e4892370b6e550e

# block kernel 87
# arguments: #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#36919_nnz_count#36923 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#36919_nnz_count#36923_local#44858 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#36919_nnz_count#36923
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
    Finch.@finch_kernel function kernel_b55e31bd9ce04eb4ad8ae1e703fec341(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#36919_stored#36930 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_stored#36931 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#36919_size#36932 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#36919_size#36933 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#36934 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_to_sparse#36934, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_699b469aae794c96a30224e8b12c162f

# block kernel 89
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ccabaf8c439d447d86a31ee4d26f7199(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ece97cc1124d4324ad79d957979bf41a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier_use_dense#36924 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#36922 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_in_dense#36922, #frontier_use_dense#36924, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1b24ded565674f09a622f683afda392e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 92
# arguments: #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#36922 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#45211 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_in_dense#36922, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_07318c7e23bb4de1b35bd696c6694130(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#36906_stored#36914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37011 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37041 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37071 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#36906_stored#37102 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#36895_alt#36983 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#36906 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#36911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#36995 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37025 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37055 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#37086 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#36895 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#36919 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#36922 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#36935 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#45301 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#36906_stored#36914, ##G_T#36906_stored#37011, ##G_T#36906_stored#37041, ##G_T#36906_stored#37071, ##G_T#36906_stored#37102, ##frontier#36895_alt#36983, ##frontier#36895_in_dense#36986, #G_T#36906, #G_stored#36911, #G_stored#36995, #G_stored#37025, #G_stored#37055, #G_stored#37086, #frontier#36895, #frontier_alt#36919, #frontier_in_dense#36922, #unvisited_alt#36935, #unvisited_in_dense#36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_604e49a6e51844b2a5481f0684d04f5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: #unvisited_in_dense#36938 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#36895_in_dense#36986 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#36982 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#36895_in_dense#36986, #unvisited_in_alt#36982, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ccb0eed71dcc47fda0aa86be34889702(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#36903 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#36903, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a2b7ee5a4b0f44e68c7c3f614d301f10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#36903 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#37110, #W_in_dense#37113, #condition#36903, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_30f8bcc314be415b842e7b6cc5de82f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 97
# arguments: #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#36903 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#37129 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#37110, #W_in_dense#37113, #condition#36903, #upd_alt#37126, #upd_in_dense#37129, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_4346a13baa59483485e458c76e964209(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#36889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#36890 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36891 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#36904 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#36904_local#45501 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#36890, #H_size#36891, #H_slice#36889, #W_alt#37110, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_82c67f3579ef4c9a9f8b737a3661c94b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#36889_stored#37118 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#36889_stored#37119 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#37110_size#37116 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#37110_size#37117 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36890 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36891 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#36889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#37120 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#37115 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#36890, #H_size#36891, #H_slice#36889, #W_alt#37110, #W_use_dense#37115, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9c81adb8d6624bcab9366e240315272f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: #H_slice#36889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#36890 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36891 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#37110_nnz_count#37114 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#37110_nnz_count#37114_local#45610 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#36890, #H_size#36891, #W_alt#37110, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#37110_nnz_count#37114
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
    Finch.@finch_kernel function kernel_3e8fc5db9a7b463586772a60bf75f2dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#37110_stored#37121 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#37110_stored#37122 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#37110_size#37123 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#37110_size#37124 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36890 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36891 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#37115 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#37125 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#36890, #H_size#36891, #W_alt#37110, #W_to_sparse#37125, #W_use_dense#37115, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_9e9759edc99f4143a325ece4fb5911dd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 102
# arguments: #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#36890 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36891 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#37115 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#36890, #H_size#36891, #W_alt#37110, #W_use_dense#37115, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0a8bede1600049d6932d6cce4c8136e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#36889 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#36890 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36891 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#37115 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#36890, #H_size#36891, #W_alt#37110, #W_use_dense#37115, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0d836b2d0a944e4bb1da1d8f62a5e045(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#37115 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#36890 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#36891 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#36890, #H_size#36891, #W_alt#37110, #W_in_dense#37113, #W_use_dense#37115, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_4e3e03ef6ab84adcab9e35584ab6c8a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#36892 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#37115 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#36905 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#36905_local#45854 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#36892, #W_alt#37110, #W_in_dense#37113, #W_use_dense#37115, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_30fd0752e91149d8961a3a9d2349f3f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#36892_stored#37134 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#36892_stored#37135 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#37126_size#37132 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#37126_size#37133 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#36892 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#37136 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#37131 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#36892, #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_use_dense#37131, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ee7cec8ed11a4ac18c91cb2a500001ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 107
# arguments: #H_slice#36892 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#37126_nnz_count#37130 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#37126_nnz_count#37130_local#45962 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#37126_nnz_count#37130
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
    Finch.@finch_kernel function kernel_5deec718f66247b299e4477b236bfcb7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#37126_stored#37137 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#37126_stored#37138 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#37126_size#37139 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#37126_size#37140 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#37131 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#37141 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_to_sparse#37141, #upd_use_dense#37131, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_344bd28822df46a5af5f6e5e94f5c5bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 109
# arguments: #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#37131 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_use_dense#37131, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_7e3b898c31b04dfeb0bb7a1cf8f220ee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#36892 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#37131 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_use_dense#37131, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_0a5d0fa2819b4ad69a98f592b93a8912(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#37131 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#37129 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_in_dense#37129, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_358b3f19f0564710a34bf0cb45407920(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 112
# arguments: ##H_slice#36892_stored#37145 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#36892_stored#37146 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#37126_size#37143 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#37126_size#37144 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#36892 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#37147 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#37142 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#36892, #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_use_dense#37142, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_ee7cec8ed11a4ac18c91cb2a500001ee

# block kernel 113
# arguments: #H_slice#36892 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#37126_nnz_count#37130 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#37126_nnz_count#37130_local#46255 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#37126_nnz_count#37130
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
    Finch.@finch_kernel function kernel_50c2b56a32604b9489f24a6b1056f8c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#37126_stored#37148 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#37126_stored#37149 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#37126_size#37150 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#37126_size#37151 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#37142 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#37152 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_to_sparse#37152, #upd_use_dense#37142, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_344bd28822df46a5af5f6e5e94f5c5bb

# block kernel 115
# arguments: #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#37142 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_use_dense#37142, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_7e3b898c31b04dfeb0bb7a1cf8f220ee

# block kernel 116
# arguments: #H_slice#36892 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#37142 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_use_dense#37142, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_42a1c9f06e154e87a72498c0a0cc8c9b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#37142 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#37129 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_in_dense#37129, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_358b3f19f0564710a34bf0cb45407920

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#37129 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_in_dense#37129, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_94019384736e4a0aaafafbe0ea32b772(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#37129 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#37110, #W_in_dense#37113, #upd_alt#37126, #upd_in_dense#37129, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e7d064b27715447d8e41ee7ff337d4bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#37110 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#37113 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#37126 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#37129 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#36900 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#36903 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#37110, #W_in_dense#37113, #condition#36903, #upd_alt#37126, #upd_in_dense#37129, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f7629f707f304b94b2e478ec06961e2d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#36898 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#46589 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_15ff6994c1754e649fb1f66cc414dd1b(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_36939, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_36939_local_37202, _init_arg_36896, _init_arg_36897, _frontier_36895, _G_T_36906, _G_stored_36911, __G_T_36906_stored_36914, _init_arg_36920, _init_arg_36921, _frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, _frontier_in_dense_36922, _init_arg_36936, _init_arg_36937, _unvisited_alt_36935, _unvisited_in_dense_36938, _init_arg_36984, _init_arg_36985, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, __frontier_36895_in_dense_36986, _G_stored_36995, __G_T_36906_stored_37011, _G_stored_37025, __G_T_36906_stored_37041, _G_stored_37055, __G_T_36906_stored_37071, _G_stored_37086, __G_T_36906_stored_37102, _init_arg_36902, __init_arg_36902_local_37560, _unvisited_size_36941, _unvisited_size_36942, _unvisited_stored_36943, _unvisited_stored_36944, _unvisited_est_36945, _unvisited_use_dense_36940, _unvisited_nnz_delta_37821, __unvisited_nnz_delta_37821_local_37907, _unvisited_stored_36946, _unvisited_stored_36947, _unvisited_size_36948, _unvisited_size_36949, _unvisited_to_sparse_36950, _unvisited_size_36951, _unvisited_size_36952, __unvisited_alt_36935_stored_36953, __unvisited_alt_36935_stored_36954, _unvisited_est_36955, __unvisited_nnz_count_36939_local_38331, _unvisited_stored_36956, _unvisited_stored_36957, _unvisited_size_36958, _unvisited_size_36959, _unvisited_to_sparse_36960, _frontier_stored_36907, _unvisited_stored_36908, _frontier_stored_36909, _G_size_36910, _unvisited_stored_36912, __G_T_36906_size_36913, _frontier_size_36915, _push_pull_cost_36916, _push_pull_cost_36917, _push_pull_condition_36918, ___frontier_36895_alt_36983_size_36989, ___frontier_36895_alt_36983_size_36990, __frontier_alt_36919_size_36991, _unvisited_stored_36992, __frontier_alt_36919_size_36993, _G_size_36994, _unvisited_stored_36996, __frontier_36895_est_36997, __frontier_36895_use_dense_36988, ____frontier_36895_alt_36983_nnz_count_36987_local_38867, ___frontier_36895_alt_36983_stored_36998, ___frontier_36895_alt_36983_stored_36999, ___frontier_36895_alt_36983_size_37000, ___frontier_36895_alt_36983_size_37001, __frontier_36895_to_sparse_37002, ___frontier_36895_alt_36983_size_37004, ___frontier_36895_alt_36983_size_37005, __frontier_alt_36919_size_37006, _unvisited_stored_37007, __G_T_36906_size_37008, _unvisited_stored_37009, __frontier_alt_36919_size_37010, __frontier_36895_est_37012, __frontier_36895_use_dense_37003, _short_circuit_39308, ____frontier_36895_alt_36983_nnz_count_36987_local_39395, ___frontier_36895_alt_36983_stored_37013, ___frontier_36895_alt_36983_stored_37014, ___frontier_36895_alt_36983_size_37015, ___frontier_36895_alt_36983_size_37016, __frontier_36895_to_sparse_37017, _short_circuit_39398, ___frontier_36895_alt_36983_size_37019, ___frontier_36895_alt_36983_size_37020, __frontier_alt_36919_size_37021, __unvisited_alt_36935_size_37022, __frontier_alt_36919_size_37023, _G_size_37024, __unvisited_alt_36935_stored_37026, __frontier_36895_est_37027, __frontier_36895_use_dense_37018, ____frontier_36895_alt_36983_nnz_count_36987_local_40024, ___frontier_36895_alt_36983_stored_37028, ___frontier_36895_alt_36983_stored_37029, ___frontier_36895_alt_36983_size_37030, ___frontier_36895_alt_36983_size_37031, __frontier_36895_to_sparse_37032, ___frontier_36895_alt_36983_size_37034, ___frontier_36895_alt_36983_size_37035, __frontier_alt_36919_size_37036, __unvisited_alt_36935_size_37037, __G_T_36906_size_37038, __unvisited_alt_36935_stored_37039, __frontier_alt_36919_size_37040, __frontier_36895_est_37042, __frontier_36895_use_dense_37033, _short_circuit_40465, ____frontier_36895_alt_36983_nnz_count_36987_local_40552, ___frontier_36895_alt_36983_stored_37043, ___frontier_36895_alt_36983_stored_37044, ___frontier_36895_alt_36983_size_37045, ___frontier_36895_alt_36983_size_37046, __frontier_36895_to_sparse_37047, _short_circuit_40555, __init_arg_36902_local_37648, _unvisited_size_36962, _unvisited_size_36963, _unvisited_stored_36964, _unvisited_stored_36965, _unvisited_est_36966, _unvisited_use_dense_36961, _unvisited_nnz_delta_41069, __unvisited_nnz_delta_41069_local_41155, _unvisited_stored_36967, _unvisited_stored_36968, _unvisited_size_36969, _unvisited_size_36970, _unvisited_to_sparse_36971, _unvisited_size_36972, _unvisited_size_36973, __unvisited_alt_36935_stored_36974, __unvisited_alt_36935_stored_36975, _unvisited_est_36976, __unvisited_nnz_count_36939_local_41579, _unvisited_stored_36977, _unvisited_stored_36978, _unvisited_size_36979, _unvisited_size_36980, _unvisited_to_sparse_36981, ___frontier_36895_alt_36983_size_37049, ___frontier_36895_alt_36983_size_37050, _frontier_stored_37051, _unvisited_stored_37052, _frontier_stored_37053, _G_size_37054, _unvisited_stored_37056, __frontier_36895_est_37057, __frontier_36895_use_dense_37048, ____frontier_36895_alt_36983_nnz_count_36987_local_42115, ___frontier_36895_alt_36983_stored_37058, ___frontier_36895_alt_36983_stored_37059, ___frontier_36895_alt_36983_size_37060, ___frontier_36895_alt_36983_size_37061, __frontier_36895_to_sparse_37062, ___frontier_36895_alt_36983_size_37064, ___frontier_36895_alt_36983_size_37065, _frontier_stored_37066, _unvisited_stored_37067, __G_T_36906_size_37068, _unvisited_stored_37069, _frontier_stored_37070, _frontier_size_37072, __frontier_36895_est_37073, __frontier_36895_use_dense_37063, _short_circuit_42558, ____frontier_36895_alt_36983_nnz_count_36987_local_42645, ___frontier_36895_alt_36983_stored_37074, ___frontier_36895_alt_36983_stored_37075, ___frontier_36895_alt_36983_size_37076, ___frontier_36895_alt_36983_size_37077, __frontier_36895_to_sparse_37078, _short_circuit_42648, ___frontier_36895_alt_36983_size_37080, ___frontier_36895_alt_36983_size_37081, _frontier_stored_37082, __unvisited_alt_36935_size_37083, _frontier_stored_37084, _G_size_37085, __unvisited_alt_36935_stored_37087, __frontier_36895_est_37088, __frontier_36895_use_dense_37079, ____frontier_36895_alt_36983_nnz_count_36987_local_43274, ___frontier_36895_alt_36983_stored_37089, ___frontier_36895_alt_36983_stored_37090, ___frontier_36895_alt_36983_size_37091, ___frontier_36895_alt_36983_size_37092, __frontier_36895_to_sparse_37093, ___frontier_36895_alt_36983_size_37095, ___frontier_36895_alt_36983_size_37096, _frontier_stored_37097, __unvisited_alt_36935_size_37098, __G_T_36906_size_37099, __unvisited_alt_36935_stored_37100, _frontier_stored_37101, _frontier_size_37103, __frontier_36895_est_37104, __frontier_36895_use_dense_37094, _short_circuit_43717, ____frontier_36895_alt_36983_nnz_count_36987_local_43804, ___frontier_36895_alt_36983_stored_37105, ___frontier_36895_alt_36983_stored_37106, ___frontier_36895_alt_36983_size_37107, ___frontier_36895_alt_36983_size_37108, __frontier_36895_to_sparse_37109, _short_circuit_43807, __frontier_alt_36919_size_36925, __frontier_alt_36919_size_36926, __frontier_36895_stored_36927, __frontier_36895_stored_36928, _frontier_est_36929, _frontier_use_dense_36924, ___frontier_alt_36919_nnz_count_36923_local_44414, __frontier_alt_36919_stored_36930, __frontier_alt_36919_stored_36931, __frontier_alt_36919_size_36932, __frontier_alt_36919_size_36933, _frontier_to_sparse_36934, ___frontier_alt_36919_nnz_count_36923_local_44858, _nonempty_local_45211, _nonempty_local_45301, _unvisited_in_alt_36982, _condition_36903, _init_arg_37111, _init_arg_37112, _W_alt_37110, __W_alt_37110_nnz_count_37114, _W_in_dense_37113, _init_arg_37127, _init_arg_37128, _upd_alt_37126, __upd_alt_37126_nnz_count_37130, _upd_in_dense_37129, _H_size_36890, _H_size_36891, _H_slice_36889, _init_arg_36904, __init_arg_36904_local_45501, __W_alt_37110_size_37116, __W_alt_37110_size_37117, __H_slice_36889_stored_37118, __H_slice_36889_stored_37119, _W_est_37120, _W_use_dense_37115, ___W_alt_37110_nnz_count_37114_local_45610, __W_alt_37110_stored_37121, __W_alt_37110_stored_37122, __W_alt_37110_size_37123, __W_alt_37110_size_37124, _W_to_sparse_37125, _H_slice_36892, _init_arg_36905, __init_arg_36905_local_45854, __upd_alt_37126_size_37132, __upd_alt_37126_size_37133, __H_slice_36892_stored_37134, __H_slice_36892_stored_37135, _upd_est_37136, _upd_use_dense_37131, ___upd_alt_37126_nnz_count_37130_local_45962, __upd_alt_37126_stored_37137, __upd_alt_37126_stored_37138, __upd_alt_37126_size_37139, __upd_alt_37126_size_37140, _upd_to_sparse_37141, __upd_alt_37126_size_37143, __upd_alt_37126_size_37144, __H_slice_36892_stored_37145, __H_slice_36892_stored_37146, _upd_est_37147, _upd_use_dense_37142, ___upd_alt_37126_nnz_count_37130_local_46255, __upd_alt_37126_stored_37148, __upd_alt_37126_stored_37149, __upd_alt_37126_size_37150, __upd_alt_37126_size_37151, _upd_to_sparse_37152, _d_36900, centrality, _centrality_36898, _nS0_local_46589
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_36939 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_36939 = glam_release!(_unvisited_nnz_count_36939, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_36939 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_36939_local_37202 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_36939, ) = kernel_7e734a1a3ebf49d9b79e78e8731c9913(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_36939, __unvisited_nnz_count_36939_local_37202, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_36939_local_37202 = glam_release!(__unvisited_nnz_count_36939_local_37202, glam_args)
    _init_arg_36896 = glam_size(frontier, 0)
    _init_arg_36897 = glam_size(frontier, 1)
    _frontier_36895 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_36896[]) * Int(_init_arg_36897[]))), Int(_init_arg_36897[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_36896[]) + 1)), zeros(Bool, Int(_init_arg_36896[]) * Int(_init_arg_36897[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_36896[])))
    _init_arg_36896 = glam_release!(_init_arg_36896, glam_args)
    _init_arg_36897 = glam_release!(_init_arg_36897, glam_args)
    _G_T_36906 = glam_transpose(G, (1, 0,))
    _G_stored_36911 = glam_dimension_size(G, 1)
    __G_T_36906_stored_36914 = glam_dimension_size(_G_T_36906, 1)
    _init_arg_36920 = glam_size(frontier, 0)
    _init_arg_36921 = glam_size(frontier, 1)
    _frontier_alt_36919 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_36920[]) * Int(_init_arg_36921[]))), Int(_init_arg_36921[])), Int(_init_arg_36920[])))
    _init_arg_36920 = glam_release!(_init_arg_36920, glam_args)
    _init_arg_36921 = glam_release!(_init_arg_36921, glam_args)
    __frontier_alt_36919_nnz_count_36923 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_36922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_36906_stored_36914, _G_T_36906, _G_stored_36911, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_c858eb9d14e74b15b46b6b96e8bd497e(__G_T_36906_stored_36914, _G_T_36906, _G_stored_36911, _frontier_36895, _frontier_alt_36919, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_36922)
    _init_arg_36936 = glam_size(unvisited, 0)
    _init_arg_36937 = glam_size(unvisited, 1)
    _unvisited_alt_36935 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_36936[]) * Int(_init_arg_36937[]))), Int(_init_arg_36937[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_36936[]) + 1)), zeros(Bool, Int(_init_arg_36936[]) * Int(_init_arg_36937[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_36936[])))
    _init_arg_36936 = glam_release!(_init_arg_36936, glam_args)
    _init_arg_36937 = glam_release!(_init_arg_36937, glam_args)
    _unvisited_in_dense_36938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_36906_stored_36914, _G_T_36906, _G_stored_36911, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_c93530d144de47e987fe59d75ea48ac5(__G_T_36906_stored_36914, _G_T_36906, _G_stored_36911, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_36938)
    _init_arg_36984 = glam_size(_frontier_36895, 0)
    _init_arg_36985 = glam_size(_frontier_36895, 1)
    __frontier_36895_alt_36983 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_36984[]) * Int(_init_arg_36985[]))), Int(_init_arg_36985[])), Int(_init_arg_36984[])))
    _init_arg_36984 = glam_release!(_init_arg_36984, glam_args)
    _init_arg_36985 = glam_release!(_init_arg_36985, glam_args)
    ___frontier_36895_alt_36983_nnz_count_36987 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_36906_stored_36914, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_a744208484a44c649530dbd97631dbc8(__G_T_36906_stored_36914, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_36895_in_dense_36986)
    _G_stored_36995 = glam_dimension_size(G, 1)
    __G_T_36906_stored_37011 = glam_dimension_size(_G_T_36906, 1)
    _G_stored_37025 = glam_dimension_size(G, 1)
    __G_T_36906_stored_37041 = glam_dimension_size(_G_T_36906, 1)
    _G_stored_37055 = glam_dimension_size(G, 1)
    __G_T_36906_stored_37071 = glam_dimension_size(_G_T_36906, 1)
    _G_stored_37086 = glam_dimension_size(G, 1)
    __G_T_36906_stored_37102 = glam_dimension_size(_G_T_36906, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7e50148db8d0463b85782cb64a0cdaa5(d, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_36895_in_dense_36986 = glam_release!(__frontier_36895_in_dense_36986, glam_args)
        if _frontier_in_dense_36922[]
            _frontier_in_dense_36922 = glam_release!(_frontier_in_dense_36922, glam_args)
            _init_arg_36902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_36902_local_37560 = Finch.Scalar{0, Int64}(0)
            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f7f4677554544bfab5bc852afbbbabeb(paths, _frontier_alt_36919, d, H, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_alt_36935, _unvisited_in_dense_36938, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_36902, __init_arg_36902_local_37560, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_36902_local_37560 = glam_release!(__init_arg_36902_local_37560, glam_args)
            _init_arg_36902 = glam_release!(_init_arg_36902, glam_args)
            if _unvisited_in_dense_36938[]
                _unvisited_in_dense_36938 = glam_release!(_unvisited_in_dense_36938, glam_args)
                _unvisited_size_36941 = glam_size(unvisited, 0)
                _unvisited_size_36942 = glam_size(unvisited, 1)
                _unvisited_stored_36943 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                _unvisited_stored_36944 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                _unvisited_est_36945 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_36940 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89677c68232f4ce8bccdebdbacd5ba26(_unvisited_stored_36943, _unvisited_stored_36944, _unvisited_size_36941, _unvisited_size_36942, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_36945, _unvisited_use_dense_36940)
                _unvisited_est_36945 = glam_release!(_unvisited_est_36945, glam_args)
                _unvisited_size_36941 = glam_release!(_unvisited_size_36941, glam_args)
                _unvisited_size_36942 = glam_release!(_unvisited_size_36942, glam_args)
                _unvisited_stored_36943 = glam_release!(_unvisited_stored_36943, glam_args)
                _unvisited_stored_36944 = glam_release!(_unvisited_stored_36944, glam_args)
                if _unvisited_use_dense_36940[]
                    _unvisited_nnz_delta_37821 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_37821_local_37907 = Finch.Scalar{0, Int64}(0)
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_36939, ) = kernel_a1d75b414899480f9732a9bd1949bcd4(unvisited, _frontier_alt_36919, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_36939, _unvisited_nnz_delta_37821, __unvisited_nnz_delta_37821_local_37907, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_37821_local_37907 = glam_release!(__unvisited_nnz_delta_37821_local_37907, glam_args)
                    _unvisited_nnz_delta_37821 = glam_release!(_unvisited_nnz_delta_37821, glam_args)
                    _unvisited_use_dense_36940 = glam_release!(_unvisited_use_dense_36940, glam_args)
                    _unvisited_stored_36946 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                    _unvisited_stored_36947 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                    _unvisited_size_36948 = glam_size(unvisited, 0)
                    _unvisited_size_36949 = glam_size(unvisited, 1)
                    _unvisited_use_dense_36940 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_36950 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_to_sparse_36950, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_01e5494240934e8299e8b923c3d446b4(_unvisited_stored_36946, _unvisited_stored_36947, _unvisited_size_36948, _unvisited_size_36949, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_36940, _unvisited_to_sparse_36950)
                    _unvisited_size_36948 = glam_release!(_unvisited_size_36948, glam_args)
                    _unvisited_size_36949 = glam_release!(_unvisited_size_36949, glam_args)
                    _unvisited_stored_36946 = glam_release!(_unvisited_stored_36946, glam_args)
                    _unvisited_stored_36947 = glam_release!(_unvisited_stored_36947, glam_args)
                    if _unvisited_to_sparse_36950[]
                        _unvisited_to_sparse_36950 = glam_release!(_unvisited_to_sparse_36950, glam_args)
                        _unvisited_alt_36935 = glam_release!(_unvisited_alt_36935, glam_args)
                        _unvisited_alt_36935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7d283bf3a79942c9a6e664db873fd865(unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_36935, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_36950 = glam_release!(_unvisited_to_sparse_36950, glam_args)
                    end
                else
                    _unvisited_alt_36935 = glam_release!(_unvisited_alt_36935, glam_args)
                    _unvisited_alt_36935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7638ba5b283b4cf8af03a7b781754f4d(unvisited, _frontier_alt_36919, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_36935, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_36938 = glam_release!(_unvisited_in_dense_36938, glam_args)
                _unvisited_size_36951 = glam_size(unvisited, 0)
                _unvisited_size_36952 = glam_size(unvisited, 1)
                __unvisited_alt_36935_stored_36953 = glam_dimension_size(_unvisited_alt_36935, 0)
                __unvisited_alt_36935_stored_36954 = glam_dimension_size(_unvisited_alt_36935, 1)
                _unvisited_est_36955 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_36940 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89677c68232f4ce8bccdebdbacd5ba26(__unvisited_alt_36935_stored_36953, __unvisited_alt_36935_stored_36954, _unvisited_size_36951, _unvisited_size_36952, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_36955, _unvisited_use_dense_36940)
                __unvisited_alt_36935_stored_36953 = glam_release!(__unvisited_alt_36935_stored_36953, glam_args)
                __unvisited_alt_36935_stored_36954 = glam_release!(__unvisited_alt_36935_stored_36954, glam_args)
                _unvisited_est_36955 = glam_release!(_unvisited_est_36955, glam_args)
                _unvisited_size_36951 = glam_release!(_unvisited_size_36951, glam_args)
                _unvisited_size_36952 = glam_release!(_unvisited_size_36952, glam_args)
                if _unvisited_use_dense_36940[]
                    _unvisited_nnz_count_36939 = glam_release!(_unvisited_nnz_count_36939, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_36935, 0), finch_size(_unvisited_alt_36935, 1), ))
                    _unvisited_nnz_count_36939 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_36939_local_38331 = Finch.Scalar{0, Int64}(0)
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_36939, ) = kernel_d3538a8f58e844d0923238aa327f01c1(_unvisited_alt_36935, _frontier_alt_36919, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_36939, __unvisited_nnz_count_36939_local_38331, finch_size(_unvisited_alt_36935, 0), finch_size(_unvisited_alt_36935, 1))
                    __unvisited_nnz_count_36939_local_38331 = glam_release!(__unvisited_nnz_count_36939_local_38331, glam_args)
                    _unvisited_use_dense_36940 = glam_release!(_unvisited_use_dense_36940, glam_args)
                    _unvisited_stored_36956 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                    _unvisited_stored_36957 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                    _unvisited_size_36958 = glam_size(unvisited, 0)
                    _unvisited_size_36959 = glam_size(unvisited, 1)
                    _unvisited_use_dense_36940 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_36960 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_to_sparse_36960, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_01e5494240934e8299e8b923c3d446b4(_unvisited_stored_36956, _unvisited_stored_36957, _unvisited_size_36958, _unvisited_size_36959, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_36940, _unvisited_to_sparse_36960)
                    _unvisited_size_36958 = glam_release!(_unvisited_size_36958, glam_args)
                    _unvisited_size_36959 = glam_release!(_unvisited_size_36959, glam_args)
                    _unvisited_stored_36956 = glam_release!(_unvisited_stored_36956, glam_args)
                    _unvisited_stored_36957 = glam_release!(_unvisited_stored_36957, glam_args)
                    if _unvisited_to_sparse_36960[]
                        _unvisited_to_sparse_36960 = glam_release!(_unvisited_to_sparse_36960, glam_args)
                        _unvisited_alt_36935 = glam_release!(_unvisited_alt_36935, glam_args)
                        _unvisited_alt_36935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7d283bf3a79942c9a6e664db873fd865(unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_36935, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_36960 = glam_release!(_unvisited_to_sparse_36960, glam_args)
                    end
                else
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59d1cea15aac45e1b583967763d1cd77(_unvisited_alt_36935, _frontier_alt_36919, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_36935, 0), finch_size(_unvisited_alt_36935, 1))
                end
            end
            _unvisited_in_dense_36938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, _unvisited_use_dense_36940, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eac2c562b6df4ee4849fc4546d09cbbe(_unvisited_use_dense_36940, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_36938)
            _frontier_stored_36907 = glam_nnz(_frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, 0)
            if _unvisited_use_dense_36940[]
                _unvisited_use_dense_36940 = glam_release!(_unvisited_use_dense_36940, glam_args)
                _unvisited_stored_36908 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                _frontier_stored_36909 = glam_nnz(_frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, 1)
                _G_size_36910 = glam_size(G, 0)
                _unvisited_stored_36912 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                __G_T_36906_size_36913 = glam_size(_G_T_36906, 0)
                _frontier_size_36915 = glam_size(_frontier_alt_36919, 1)
                _push_pull_cost_36916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_36917 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_36918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _push_pull_condition_36918, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_82a305bb872f4a21a1eae59dea442086(_frontier_stored_36907, _unvisited_stored_36908, _frontier_stored_36909, _G_size_36910, _G_stored_36911, _unvisited_stored_36912, __G_T_36906_size_36913, __G_T_36906_stored_36914, _frontier_size_36915, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_36916, _push_pull_cost_36917, _push_pull_condition_36918)
                __G_T_36906_size_36913 = glam_release!(__G_T_36906_size_36913, glam_args)
                _G_size_36910 = glam_release!(_G_size_36910, glam_args)
                _frontier_size_36915 = glam_release!(_frontier_size_36915, glam_args)
                _frontier_stored_36907 = glam_release!(_frontier_stored_36907, glam_args)
                _frontier_stored_36909 = glam_release!(_frontier_stored_36909, glam_args)
                _push_pull_cost_36916 = glam_release!(_push_pull_cost_36916, glam_args)
                _push_pull_cost_36917 = glam_release!(_push_pull_cost_36917, glam_args)
                _unvisited_stored_36908 = glam_release!(_unvisited_stored_36908, glam_args)
                _unvisited_stored_36912 = glam_release!(_unvisited_stored_36912, glam_args)
                if _push_pull_condition_36918[]
                    _push_pull_condition_36918 = glam_release!(_push_pull_condition_36918, glam_args)
                    ___frontier_36895_alt_36983_size_36989 = glam_size(__frontier_36895_alt_36983, 0)
                    ___frontier_36895_alt_36983_size_36990 = glam_size(__frontier_36895_alt_36983, 1)
                    __frontier_alt_36919_size_36991 = glam_size(_frontier_alt_36919, 0)
                    _unvisited_stored_36992 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                    __frontier_alt_36919_size_36993 = glam_size(_frontier_alt_36919, 1)
                    _G_size_36994 = glam_size(G, 0)
                    _unvisited_stored_36996 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                    __frontier_36895_est_36997 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_36895_use_dense_36988 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_36988, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9280d644eb4a4115904acc5276b3cebc(__frontier_alt_36919_size_36991, _unvisited_stored_36992, __frontier_alt_36919_size_36993, _G_size_36994, _G_stored_36995, _unvisited_stored_36996, ___frontier_36895_alt_36983_size_36989, ___frontier_36895_alt_36983_size_36990, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_est_36997, __frontier_36895_use_dense_36988)
                    ___frontier_36895_alt_36983_size_36989 = glam_release!(___frontier_36895_alt_36983_size_36989, glam_args)
                    ___frontier_36895_alt_36983_size_36990 = glam_release!(___frontier_36895_alt_36983_size_36990, glam_args)
                    __frontier_36895_est_36997 = glam_release!(__frontier_36895_est_36997, glam_args)
                    __frontier_alt_36919_size_36991 = glam_release!(__frontier_alt_36919_size_36991, glam_args)
                    __frontier_alt_36919_size_36993 = glam_release!(__frontier_alt_36919_size_36993, glam_args)
                    _G_size_36994 = glam_release!(_G_size_36994, glam_args)
                    _unvisited_stored_36992 = glam_release!(_unvisited_stored_36992, glam_args)
                    _unvisited_stored_36996 = glam_release!(_unvisited_stored_36996, glam_args)
                    if __frontier_36895_use_dense_36988[]
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
                        __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
                        __frontier_36895_alt_36983 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_36919, 0), finch_size(G, 1), ))
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_36895_alt_36983_nnz_count_36987_local_38867 = Finch.Scalar{0, Int64}(0)
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_36895_alt_36983_nnz_count_36987, ) = kernel_5cb09ef06b55459a970bb01e7b602d21(_frontier_alt_36919, G, unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_alt_36935, _unvisited_in_dense_36938, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, ____frontier_36895_alt_36983_nnz_count_36987_local_38867, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), finch_size(G, 1))
                        ____frontier_36895_alt_36983_nnz_count_36987_local_38867 = glam_release!(____frontier_36895_alt_36983_nnz_count_36987_local_38867, glam_args)
                        __frontier_36895_use_dense_36988 = glam_release!(__frontier_36895_use_dense_36988, glam_args)
                        ___frontier_36895_alt_36983_stored_36998 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
                        ___frontier_36895_alt_36983_stored_36999 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
                        ___frontier_36895_alt_36983_size_37000 = glam_size(__frontier_36895_alt_36983, 0)
                        ___frontier_36895_alt_36983_size_37001 = glam_size(__frontier_36895_alt_36983, 1)
                        __frontier_36895_use_dense_36988 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_36895_to_sparse_37002 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_to_sparse_37002, __frontier_36895_use_dense_36988, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8e795ea32398494daccfafb4bbc78087(___frontier_36895_alt_36983_stored_36998, ___frontier_36895_alt_36983_stored_36999, ___frontier_36895_alt_36983_size_37000, ___frontier_36895_alt_36983_size_37001, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_use_dense_36988, __frontier_36895_to_sparse_37002)
                        ___frontier_36895_alt_36983_size_37000 = glam_release!(___frontier_36895_alt_36983_size_37000, glam_args)
                        ___frontier_36895_alt_36983_size_37001 = glam_release!(___frontier_36895_alt_36983_size_37001, glam_args)
                        ___frontier_36895_alt_36983_stored_36998 = glam_release!(___frontier_36895_alt_36983_stored_36998, glam_args)
                        ___frontier_36895_alt_36983_stored_36999 = glam_release!(___frontier_36895_alt_36983_stored_36999, glam_args)
                        if __frontier_36895_to_sparse_37002[]
                            __frontier_36895_to_sparse_37002 = glam_release!(__frontier_36895_to_sparse_37002, glam_args)
                            _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                            _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_36988, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b07e8823f61b48d19d25a94c461fd064(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_use_dense_36988, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                        else
                            __frontier_36895_to_sparse_37002 = glam_release!(__frontier_36895_to_sparse_37002, glam_args)
                        end
                    else
                        _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                        _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_36919, 0), finch_size(G, 1), ))
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_36988, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_efeb4847e0414e329809101d00910489(_frontier_alt_36919, G, unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_36988, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _unvisited_alt_36935, _unvisited_in_dense_36938, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_36895, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), finch_size(G, 1))
                    end
                    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(__frontier_36895_use_dense_36988, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_in_dense_36986)
                    __frontier_36895_use_dense_36988 = glam_release!(__frontier_36895_use_dense_36988, glam_args)
                else
                    _push_pull_condition_36918 = glam_release!(_push_pull_condition_36918, glam_args)
                    ___frontier_36895_alt_36983_size_37004 = glam_size(__frontier_36895_alt_36983, 0)
                    ___frontier_36895_alt_36983_size_37005 = glam_size(__frontier_36895_alt_36983, 1)
                    __frontier_alt_36919_size_37006 = glam_size(_frontier_alt_36919, 0)
                    _unvisited_stored_37007 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                    __G_T_36906_size_37008 = glam_size(_G_T_36906, 0)
                    _unvisited_stored_37009 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                    __frontier_alt_36919_size_37010 = glam_size(_frontier_alt_36919, 1)
                    __frontier_36895_est_37012 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_36895_use_dense_37003 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37003, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dcdbbf7e72d34271bc9aff2c05ad8dab(__frontier_alt_36919_size_37006, _unvisited_stored_37007, __G_T_36906_size_37008, _unvisited_stored_37009, __frontier_alt_36919_size_37010, __G_T_36906_stored_37011, ___frontier_36895_alt_36983_size_37004, ___frontier_36895_alt_36983_size_37005, __G_T_36906_stored_36914, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_est_37012, __frontier_36895_use_dense_37003)
                    ___frontier_36895_alt_36983_size_37004 = glam_release!(___frontier_36895_alt_36983_size_37004, glam_args)
                    ___frontier_36895_alt_36983_size_37005 = glam_release!(___frontier_36895_alt_36983_size_37005, glam_args)
                    __G_T_36906_size_37008 = glam_release!(__G_T_36906_size_37008, glam_args)
                    __frontier_36895_est_37012 = glam_release!(__frontier_36895_est_37012, glam_args)
                    __frontier_alt_36919_size_37006 = glam_release!(__frontier_alt_36919_size_37006, glam_args)
                    __frontier_alt_36919_size_37010 = glam_release!(__frontier_alt_36919_size_37010, glam_args)
                    _unvisited_stored_37007 = glam_release!(_unvisited_stored_37007, glam_args)
                    _unvisited_stored_37009 = glam_release!(_unvisited_stored_37009, glam_args)
                    if __frontier_36895_use_dense_37003[]
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
                        __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
                        __frontier_36895_alt_36983 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_36919, 0), finch_size(_G_T_36906, 0), ))
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_39308 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_36895_alt_36983_nnz_count_36987_local_39395 = Finch.Scalar{0, Int64}(0)
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_36895_alt_36983_nnz_count_36987, ) = kernel_2f713a32adb049ff89636a3c1a0a4430(_frontier_alt_36919, _G_T_36906, unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, _short_circuit_39308, ____frontier_36895_alt_36983_nnz_count_36987_local_39395, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), finch_size(_G_T_36906, 0))
                        ____frontier_36895_alt_36983_nnz_count_36987_local_39395 = glam_release!(____frontier_36895_alt_36983_nnz_count_36987_local_39395, glam_args)
                        __frontier_36895_use_dense_37003 = glam_release!(__frontier_36895_use_dense_37003, glam_args)
                        _short_circuit_39308 = glam_release!(_short_circuit_39308, glam_args)
                        ___frontier_36895_alt_36983_stored_37013 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
                        ___frontier_36895_alt_36983_stored_37014 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
                        ___frontier_36895_alt_36983_size_37015 = glam_size(__frontier_36895_alt_36983, 0)
                        ___frontier_36895_alt_36983_size_37016 = glam_size(__frontier_36895_alt_36983, 1)
                        __frontier_36895_use_dense_37003 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_36895_to_sparse_37017 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_to_sparse_37017, __frontier_36895_use_dense_37003, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8e795ea32398494daccfafb4bbc78087(___frontier_36895_alt_36983_stored_37013, ___frontier_36895_alt_36983_stored_37014, ___frontier_36895_alt_36983_size_37015, ___frontier_36895_alt_36983_size_37016, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_use_dense_37003, __frontier_36895_to_sparse_37017)
                        ___frontier_36895_alt_36983_size_37015 = glam_release!(___frontier_36895_alt_36983_size_37015, glam_args)
                        ___frontier_36895_alt_36983_size_37016 = glam_release!(___frontier_36895_alt_36983_size_37016, glam_args)
                        ___frontier_36895_alt_36983_stored_37013 = glam_release!(___frontier_36895_alt_36983_stored_37013, glam_args)
                        ___frontier_36895_alt_36983_stored_37014 = glam_release!(___frontier_36895_alt_36983_stored_37014, glam_args)
                        if __frontier_36895_to_sparse_37017[]
                            __frontier_36895_to_sparse_37017 = glam_release!(__frontier_36895_to_sparse_37017, glam_args)
                            _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                            _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37003, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b07e8823f61b48d19d25a94c461fd064(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_use_dense_37003, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                        else
                            __frontier_36895_to_sparse_37017 = glam_release!(__frontier_36895_to_sparse_37017, glam_args)
                        end
                    else
                        _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                        _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_36919, 0), finch_size(_G_T_36906, 0), ))
                        _short_circuit_39398 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37003, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6f71eb24132343218f156a6e91173e18(_frontier_alt_36919, _G_T_36906, unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37003, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_36895, _short_circuit_39398, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), finch_size(_G_T_36906, 0))
                        _short_circuit_39398 = glam_release!(_short_circuit_39398, glam_args)
                    end
                    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(__frontier_36895_use_dense_37003, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_in_dense_36986)
                    __frontier_36895_use_dense_37003 = glam_release!(__frontier_36895_use_dense_37003, glam_args)
                end
            else
                _unvisited_use_dense_36940 = glam_release!(_unvisited_use_dense_36940, glam_args)
                _unvisited_stored_36908 = glam_dimension_size(_unvisited_alt_36935, 0)
                _frontier_stored_36909 = glam_nnz(_frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, 1)
                _G_size_36910 = glam_size(G, 0)
                _unvisited_stored_36912 = glam_dimension_size(_unvisited_alt_36935, 1)
                __G_T_36906_size_36913 = glam_size(_G_T_36906, 0)
                _frontier_size_36915 = glam_size(_frontier_alt_36919, 1)
                _push_pull_cost_36916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_36917 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_36918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _push_pull_condition_36918, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_82a305bb872f4a21a1eae59dea442086(_frontier_stored_36907, _unvisited_stored_36908, _frontier_stored_36909, _G_size_36910, _G_stored_36911, _unvisited_stored_36912, __G_T_36906_size_36913, __G_T_36906_stored_36914, _frontier_size_36915, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_36916, _push_pull_cost_36917, _push_pull_condition_36918)
                __G_T_36906_size_36913 = glam_release!(__G_T_36906_size_36913, glam_args)
                _G_size_36910 = glam_release!(_G_size_36910, glam_args)
                _frontier_size_36915 = glam_release!(_frontier_size_36915, glam_args)
                _frontier_stored_36907 = glam_release!(_frontier_stored_36907, glam_args)
                _frontier_stored_36909 = glam_release!(_frontier_stored_36909, glam_args)
                _push_pull_cost_36916 = glam_release!(_push_pull_cost_36916, glam_args)
                _push_pull_cost_36917 = glam_release!(_push_pull_cost_36917, glam_args)
                _unvisited_stored_36908 = glam_release!(_unvisited_stored_36908, glam_args)
                _unvisited_stored_36912 = glam_release!(_unvisited_stored_36912, glam_args)
                if _push_pull_condition_36918[]
                    _push_pull_condition_36918 = glam_release!(_push_pull_condition_36918, glam_args)
                    ___frontier_36895_alt_36983_size_37019 = glam_size(__frontier_36895_alt_36983, 0)
                    ___frontier_36895_alt_36983_size_37020 = glam_size(__frontier_36895_alt_36983, 1)
                    __frontier_alt_36919_size_37021 = glam_size(_frontier_alt_36919, 0)
                    __unvisited_alt_36935_size_37022 = glam_size(_unvisited_alt_36935, 0)
                    __frontier_alt_36919_size_37023 = glam_size(_frontier_alt_36919, 1)
                    _G_size_37024 = glam_size(G, 0)
                    __unvisited_alt_36935_stored_37026 = glam_dimension_size(_unvisited_alt_36935, 1)
                    __frontier_36895_est_37027 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_36895_use_dense_37018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37018, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_59e20d0ac77542c89319bb8c573d0553(__frontier_alt_36919_size_37021, __unvisited_alt_36935_size_37022, __frontier_alt_36919_size_37023, _G_size_37024, _G_stored_37025, __unvisited_alt_36935_stored_37026, ___frontier_36895_alt_36983_size_37019, ___frontier_36895_alt_36983_size_37020, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_est_37027, __frontier_36895_use_dense_37018)
                    ___frontier_36895_alt_36983_size_37019 = glam_release!(___frontier_36895_alt_36983_size_37019, glam_args)
                    ___frontier_36895_alt_36983_size_37020 = glam_release!(___frontier_36895_alt_36983_size_37020, glam_args)
                    __frontier_36895_est_37027 = glam_release!(__frontier_36895_est_37027, glam_args)
                    __frontier_alt_36919_size_37021 = glam_release!(__frontier_alt_36919_size_37021, glam_args)
                    __frontier_alt_36919_size_37023 = glam_release!(__frontier_alt_36919_size_37023, glam_args)
                    __unvisited_alt_36935_size_37022 = glam_release!(__unvisited_alt_36935_size_37022, glam_args)
                    __unvisited_alt_36935_stored_37026 = glam_release!(__unvisited_alt_36935_stored_37026, glam_args)
                    _G_size_37024 = glam_release!(_G_size_37024, glam_args)
                    if __frontier_36895_use_dense_37018[]
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
                        __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
                        __frontier_36895_alt_36983 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_36919, 0), finch_size(G, 1), ))
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_36895_alt_36983_nnz_count_36987_local_40024 = Finch.Scalar{0, Int64}(0)
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_36895_alt_36983_nnz_count_36987, ) = kernel_172a8c6a6b1e4017b353ff0fbf1ee21f(_frontier_alt_36919, G, _unvisited_alt_36935, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_in_dense_36938, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, ____frontier_36895_alt_36983_nnz_count_36987_local_40024, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), finch_size(G, 1))
                        ____frontier_36895_alt_36983_nnz_count_36987_local_40024 = glam_release!(____frontier_36895_alt_36983_nnz_count_36987_local_40024, glam_args)
                        __frontier_36895_use_dense_37018 = glam_release!(__frontier_36895_use_dense_37018, glam_args)
                        ___frontier_36895_alt_36983_stored_37028 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
                        ___frontier_36895_alt_36983_stored_37029 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
                        ___frontier_36895_alt_36983_size_37030 = glam_size(__frontier_36895_alt_36983, 0)
                        ___frontier_36895_alt_36983_size_37031 = glam_size(__frontier_36895_alt_36983, 1)
                        __frontier_36895_use_dense_37018 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_36895_to_sparse_37032 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_to_sparse_37032, __frontier_36895_use_dense_37018, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8e795ea32398494daccfafb4bbc78087(___frontier_36895_alt_36983_stored_37028, ___frontier_36895_alt_36983_stored_37029, ___frontier_36895_alt_36983_size_37030, ___frontier_36895_alt_36983_size_37031, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_use_dense_37018, __frontier_36895_to_sparse_37032)
                        ___frontier_36895_alt_36983_size_37030 = glam_release!(___frontier_36895_alt_36983_size_37030, glam_args)
                        ___frontier_36895_alt_36983_size_37031 = glam_release!(___frontier_36895_alt_36983_size_37031, glam_args)
                        ___frontier_36895_alt_36983_stored_37028 = glam_release!(___frontier_36895_alt_36983_stored_37028, glam_args)
                        ___frontier_36895_alt_36983_stored_37029 = glam_release!(___frontier_36895_alt_36983_stored_37029, glam_args)
                        if __frontier_36895_to_sparse_37032[]
                            __frontier_36895_to_sparse_37032 = glam_release!(__frontier_36895_to_sparse_37032, glam_args)
                            _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                            _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37018, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b07e8823f61b48d19d25a94c461fd064(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_use_dense_37018, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                        else
                            __frontier_36895_to_sparse_37032 = glam_release!(__frontier_36895_to_sparse_37032, glam_args)
                        end
                    else
                        _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                        _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_36919, 0), finch_size(G, 1), ))
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37018, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1042f85df0b2466c9be0224bcbb77251(_frontier_alt_36919, G, _unvisited_alt_36935, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37018, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _unvisited_in_dense_36938, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), finch_size(G, 1))
                    end
                    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(__frontier_36895_use_dense_37018, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_in_dense_36986)
                    __frontier_36895_use_dense_37018 = glam_release!(__frontier_36895_use_dense_37018, glam_args)
                else
                    _push_pull_condition_36918 = glam_release!(_push_pull_condition_36918, glam_args)
                    ___frontier_36895_alt_36983_size_37034 = glam_size(__frontier_36895_alt_36983, 0)
                    ___frontier_36895_alt_36983_size_37035 = glam_size(__frontier_36895_alt_36983, 1)
                    __frontier_alt_36919_size_37036 = glam_size(_frontier_alt_36919, 0)
                    __unvisited_alt_36935_size_37037 = glam_size(_unvisited_alt_36935, 0)
                    __G_T_36906_size_37038 = glam_size(_G_T_36906, 0)
                    __unvisited_alt_36935_stored_37039 = glam_dimension_size(_unvisited_alt_36935, 1)
                    __frontier_alt_36919_size_37040 = glam_size(_frontier_alt_36919, 1)
                    __frontier_36895_est_37042 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_36895_use_dense_37033 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37033, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a31bfe04927b489da063a9750035a26e(__frontier_alt_36919_size_37036, __unvisited_alt_36935_size_37037, __G_T_36906_size_37038, __unvisited_alt_36935_stored_37039, __frontier_alt_36919_size_37040, __G_T_36906_stored_37041, ___frontier_36895_alt_36983_size_37034, ___frontier_36895_alt_36983_size_37035, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_est_37042, __frontier_36895_use_dense_37033)
                    ___frontier_36895_alt_36983_size_37034 = glam_release!(___frontier_36895_alt_36983_size_37034, glam_args)
                    ___frontier_36895_alt_36983_size_37035 = glam_release!(___frontier_36895_alt_36983_size_37035, glam_args)
                    __G_T_36906_size_37038 = glam_release!(__G_T_36906_size_37038, glam_args)
                    __frontier_36895_est_37042 = glam_release!(__frontier_36895_est_37042, glam_args)
                    __frontier_alt_36919_size_37036 = glam_release!(__frontier_alt_36919_size_37036, glam_args)
                    __frontier_alt_36919_size_37040 = glam_release!(__frontier_alt_36919_size_37040, glam_args)
                    __unvisited_alt_36935_size_37037 = glam_release!(__unvisited_alt_36935_size_37037, glam_args)
                    __unvisited_alt_36935_stored_37039 = glam_release!(__unvisited_alt_36935_stored_37039, glam_args)
                    if __frontier_36895_use_dense_37033[]
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
                        __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
                        __frontier_36895_alt_36983 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_36919, 0), finch_size(_G_T_36906, 0), ))
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_40465 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_36895_alt_36983_nnz_count_36987_local_40552 = Finch.Scalar{0, Int64}(0)
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_36895_alt_36983_nnz_count_36987, ) = kernel_19aa862b377642df8fbf63d5c43cba89(_frontier_alt_36919, _G_T_36906, _unvisited_alt_36935, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, _short_circuit_40465, ____frontier_36895_alt_36983_nnz_count_36987_local_40552, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), finch_size(_G_T_36906, 0))
                        ____frontier_36895_alt_36983_nnz_count_36987_local_40552 = glam_release!(____frontier_36895_alt_36983_nnz_count_36987_local_40552, glam_args)
                        __frontier_36895_use_dense_37033 = glam_release!(__frontier_36895_use_dense_37033, glam_args)
                        _short_circuit_40465 = glam_release!(_short_circuit_40465, glam_args)
                        ___frontier_36895_alt_36983_stored_37043 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
                        ___frontier_36895_alt_36983_stored_37044 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
                        ___frontier_36895_alt_36983_size_37045 = glam_size(__frontier_36895_alt_36983, 0)
                        ___frontier_36895_alt_36983_size_37046 = glam_size(__frontier_36895_alt_36983, 1)
                        __frontier_36895_use_dense_37033 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_36895_to_sparse_37047 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_to_sparse_37047, __frontier_36895_use_dense_37033, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8e795ea32398494daccfafb4bbc78087(___frontier_36895_alt_36983_stored_37043, ___frontier_36895_alt_36983_stored_37044, ___frontier_36895_alt_36983_size_37045, ___frontier_36895_alt_36983_size_37046, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_use_dense_37033, __frontier_36895_to_sparse_37047)
                        ___frontier_36895_alt_36983_size_37045 = glam_release!(___frontier_36895_alt_36983_size_37045, glam_args)
                        ___frontier_36895_alt_36983_size_37046 = glam_release!(___frontier_36895_alt_36983_size_37046, glam_args)
                        ___frontier_36895_alt_36983_stored_37043 = glam_release!(___frontier_36895_alt_36983_stored_37043, glam_args)
                        ___frontier_36895_alt_36983_stored_37044 = glam_release!(___frontier_36895_alt_36983_stored_37044, glam_args)
                        if __frontier_36895_to_sparse_37047[]
                            __frontier_36895_to_sparse_37047 = glam_release!(__frontier_36895_to_sparse_37047, glam_args)
                            _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                            _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37033, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b07e8823f61b48d19d25a94c461fd064(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_use_dense_37033, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                        else
                            __frontier_36895_to_sparse_37047 = glam_release!(__frontier_36895_to_sparse_37047, glam_args)
                        end
                    else
                        _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                        _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_36919, 0), finch_size(_G_T_36906, 0), ))
                        _short_circuit_40555 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37033, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_543a3f811c2a453681c353b49652acfc(_frontier_alt_36919, _G_T_36906, _unvisited_alt_36935, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37033, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, _short_circuit_40555, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), finch_size(_G_T_36906, 0))
                        _short_circuit_40555 = glam_release!(_short_circuit_40555, glam_args)
                    end
                    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(__frontier_36895_use_dense_37033, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_in_dense_36986)
                    __frontier_36895_use_dense_37033 = glam_release!(__frontier_36895_use_dense_37033, glam_args)
                end
            end
        else
            _frontier_in_dense_36922 = glam_release!(_frontier_in_dense_36922, glam_args)
            _init_arg_36902 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_36902_local_37648 = Finch.Scalar{0, Int64}(0)
            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d325f3263daf447fb2469919729ddcae(paths, frontier, d, H, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, W, bc_update, nS0, unvisited, upd, _init_arg_36902, __init_arg_36902_local_37648, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_36902_local_37648 = glam_release!(__init_arg_36902_local_37648, glam_args)
            _init_arg_36902 = glam_release!(_init_arg_36902, glam_args)
            if _unvisited_in_dense_36938[]
                _unvisited_in_dense_36938 = glam_release!(_unvisited_in_dense_36938, glam_args)
                _unvisited_size_36962 = glam_size(unvisited, 0)
                _unvisited_size_36963 = glam_size(unvisited, 1)
                _unvisited_stored_36964 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                _unvisited_stored_36965 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                _unvisited_est_36966 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_36961 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89677c68232f4ce8bccdebdbacd5ba26(_unvisited_stored_36964, _unvisited_stored_36965, _unvisited_size_36962, _unvisited_size_36963, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_36966, _unvisited_use_dense_36961)
                _unvisited_est_36966 = glam_release!(_unvisited_est_36966, glam_args)
                _unvisited_size_36962 = glam_release!(_unvisited_size_36962, glam_args)
                _unvisited_size_36963 = glam_release!(_unvisited_size_36963, glam_args)
                _unvisited_stored_36964 = glam_release!(_unvisited_stored_36964, glam_args)
                _unvisited_stored_36965 = glam_release!(_unvisited_stored_36965, glam_args)
                if _unvisited_use_dense_36961[]
                    _unvisited_nnz_delta_41069 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_41069_local_41155 = Finch.Scalar{0, Int64}(0)
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_36939, ) = kernel_716414fd93ad46a795d37473e75a5836(unvisited, frontier, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_36939, _unvisited_nnz_delta_41069, __unvisited_nnz_delta_41069_local_41155, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_41069_local_41155 = glam_release!(__unvisited_nnz_delta_41069_local_41155, glam_args)
                    _unvisited_nnz_delta_41069 = glam_release!(_unvisited_nnz_delta_41069, glam_args)
                    _unvisited_use_dense_36961 = glam_release!(_unvisited_use_dense_36961, glam_args)
                    _unvisited_stored_36967 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                    _unvisited_stored_36968 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                    _unvisited_size_36969 = glam_size(unvisited, 0)
                    _unvisited_size_36970 = glam_size(unvisited, 1)
                    _unvisited_use_dense_36961 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_36971 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_to_sparse_36971, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_01e5494240934e8299e8b923c3d446b4(_unvisited_stored_36967, _unvisited_stored_36968, _unvisited_size_36969, _unvisited_size_36970, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_36961, _unvisited_to_sparse_36971)
                    _unvisited_size_36969 = glam_release!(_unvisited_size_36969, glam_args)
                    _unvisited_size_36970 = glam_release!(_unvisited_size_36970, glam_args)
                    _unvisited_stored_36967 = glam_release!(_unvisited_stored_36967, glam_args)
                    _unvisited_stored_36968 = glam_release!(_unvisited_stored_36968, glam_args)
                    if _unvisited_to_sparse_36971[]
                        _unvisited_to_sparse_36971 = glam_release!(_unvisited_to_sparse_36971, glam_args)
                        _unvisited_alt_36935 = glam_release!(_unvisited_alt_36935, glam_args)
                        _unvisited_alt_36935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7d283bf3a79942c9a6e664db873fd865(unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_36935, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_36971 = glam_release!(_unvisited_to_sparse_36971, glam_args)
                    end
                else
                    _unvisited_alt_36935 = glam_release!(_unvisited_alt_36935, glam_args)
                    _unvisited_alt_36935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1b0b04d6773f4be18aa03a35ee60344f(unvisited, frontier, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_use_dense_36961, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_36935, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_36938 = glam_release!(_unvisited_in_dense_36938, glam_args)
                _unvisited_size_36972 = glam_size(unvisited, 0)
                _unvisited_size_36973 = glam_size(unvisited, 1)
                __unvisited_alt_36935_stored_36974 = glam_dimension_size(_unvisited_alt_36935, 0)
                __unvisited_alt_36935_stored_36975 = glam_dimension_size(_unvisited_alt_36935, 1)
                _unvisited_est_36976 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_36961 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89677c68232f4ce8bccdebdbacd5ba26(__unvisited_alt_36935_stored_36974, __unvisited_alt_36935_stored_36975, _unvisited_size_36972, _unvisited_size_36973, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_36976, _unvisited_use_dense_36961)
                __unvisited_alt_36935_stored_36974 = glam_release!(__unvisited_alt_36935_stored_36974, glam_args)
                __unvisited_alt_36935_stored_36975 = glam_release!(__unvisited_alt_36935_stored_36975, glam_args)
                _unvisited_est_36976 = glam_release!(_unvisited_est_36976, glam_args)
                _unvisited_size_36972 = glam_release!(_unvisited_size_36972, glam_args)
                _unvisited_size_36973 = glam_release!(_unvisited_size_36973, glam_args)
                if _unvisited_use_dense_36961[]
                    _unvisited_nnz_count_36939 = glam_release!(_unvisited_nnz_count_36939, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_36935, 0), finch_size(_unvisited_alt_36935, 1), ))
                    _unvisited_nnz_count_36939 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_36939_local_41579 = Finch.Scalar{0, Int64}(0)
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_36939, ) = kernel_f85d610b42664e1c8726f8595a68b87f(_unvisited_alt_36935, frontier, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_36939, __unvisited_nnz_count_36939_local_41579, finch_size(_unvisited_alt_36935, 0), finch_size(_unvisited_alt_36935, 1))
                    __unvisited_nnz_count_36939_local_41579 = glam_release!(__unvisited_nnz_count_36939_local_41579, glam_args)
                    _unvisited_use_dense_36961 = glam_release!(_unvisited_use_dense_36961, glam_args)
                    _unvisited_stored_36977 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                    _unvisited_stored_36978 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                    _unvisited_size_36979 = glam_size(unvisited, 0)
                    _unvisited_size_36980 = glam_size(unvisited, 1)
                    _unvisited_use_dense_36961 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_36981 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_to_sparse_36981, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_01e5494240934e8299e8b923c3d446b4(_unvisited_stored_36977, _unvisited_stored_36978, _unvisited_size_36979, _unvisited_size_36980, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_36961, _unvisited_to_sparse_36981)
                    _unvisited_size_36979 = glam_release!(_unvisited_size_36979, glam_args)
                    _unvisited_size_36980 = glam_release!(_unvisited_size_36980, glam_args)
                    _unvisited_stored_36977 = glam_release!(_unvisited_stored_36977, glam_args)
                    _unvisited_stored_36978 = glam_release!(_unvisited_stored_36978, glam_args)
                    if _unvisited_to_sparse_36981[]
                        _unvisited_to_sparse_36981 = glam_release!(_unvisited_to_sparse_36981, glam_args)
                        _unvisited_alt_36935 = glam_release!(_unvisited_alt_36935, glam_args)
                        _unvisited_alt_36935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7d283bf3a79942c9a6e664db873fd865(unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_36935, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_36981 = glam_release!(_unvisited_to_sparse_36981, glam_args)
                    end
                else
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f2115cd8b3774c31a685e5e6d87fb47d(_unvisited_alt_36935, frontier, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_use_dense_36961, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_36935, 0), finch_size(_unvisited_alt_36935, 1))
                end
            end
            _unvisited_in_dense_36938 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, _unvisited_use_dense_36961, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_eac2c562b6df4ee4849fc4546d09cbbe(_unvisited_use_dense_36961, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_36938)
            _frontier_stored_36907 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_36961[]
                _unvisited_use_dense_36961 = glam_release!(_unvisited_use_dense_36961, glam_args)
                _unvisited_stored_36908 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                _frontier_stored_36909 = glam_dimension_size(frontier, 1)
                _G_size_36910 = glam_size(G, 0)
                _unvisited_stored_36912 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                __G_T_36906_size_36913 = glam_size(_G_T_36906, 0)
                _frontier_size_36915 = glam_size(frontier, 1)
                _push_pull_cost_36916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_36917 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_36918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _push_pull_condition_36918, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_82a305bb872f4a21a1eae59dea442086(_frontier_stored_36907, _unvisited_stored_36908, _frontier_stored_36909, _G_size_36910, _G_stored_36911, _unvisited_stored_36912, __G_T_36906_size_36913, __G_T_36906_stored_36914, _frontier_size_36915, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_36916, _push_pull_cost_36917, _push_pull_condition_36918)
                __G_T_36906_size_36913 = glam_release!(__G_T_36906_size_36913, glam_args)
                _G_size_36910 = glam_release!(_G_size_36910, glam_args)
                _frontier_size_36915 = glam_release!(_frontier_size_36915, glam_args)
                _frontier_stored_36907 = glam_release!(_frontier_stored_36907, glam_args)
                _frontier_stored_36909 = glam_release!(_frontier_stored_36909, glam_args)
                _push_pull_cost_36916 = glam_release!(_push_pull_cost_36916, glam_args)
                _push_pull_cost_36917 = glam_release!(_push_pull_cost_36917, glam_args)
                _unvisited_stored_36908 = glam_release!(_unvisited_stored_36908, glam_args)
                _unvisited_stored_36912 = glam_release!(_unvisited_stored_36912, glam_args)
                if _push_pull_condition_36918[]
                    _push_pull_condition_36918 = glam_release!(_push_pull_condition_36918, glam_args)
                    ___frontier_36895_alt_36983_size_37049 = glam_size(__frontier_36895_alt_36983, 0)
                    ___frontier_36895_alt_36983_size_37050 = glam_size(__frontier_36895_alt_36983, 1)
                    _frontier_stored_37051 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_37052 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                    _frontier_stored_37053 = glam_dimension_size(frontier, 1)
                    _G_size_37054 = glam_size(G, 0)
                    _unvisited_stored_37056 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                    __frontier_36895_est_37057 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_36895_use_dense_37048 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37048, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_39e3fd8e0a55488cb521dfb3eedc66df(_frontier_stored_37051, _unvisited_stored_37052, _frontier_stored_37053, _G_size_37054, _G_stored_37055, _unvisited_stored_37056, ___frontier_36895_alt_36983_size_37049, ___frontier_36895_alt_36983_size_37050, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_est_37057, __frontier_36895_use_dense_37048)
                    ___frontier_36895_alt_36983_size_37049 = glam_release!(___frontier_36895_alt_36983_size_37049, glam_args)
                    ___frontier_36895_alt_36983_size_37050 = glam_release!(___frontier_36895_alt_36983_size_37050, glam_args)
                    __frontier_36895_est_37057 = glam_release!(__frontier_36895_est_37057, glam_args)
                    _G_size_37054 = glam_release!(_G_size_37054, glam_args)
                    _frontier_stored_37051 = glam_release!(_frontier_stored_37051, glam_args)
                    _frontier_stored_37053 = glam_release!(_frontier_stored_37053, glam_args)
                    _unvisited_stored_37052 = glam_release!(_unvisited_stored_37052, glam_args)
                    _unvisited_stored_37056 = glam_release!(_unvisited_stored_37056, glam_args)
                    if __frontier_36895_use_dense_37048[]
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
                        __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
                        __frontier_36895_alt_36983 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_36895_alt_36983_nnz_count_36987_local_42115 = Finch.Scalar{0, Int64}(0)
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_36895_alt_36983_nnz_count_36987, ) = kernel_2ce21cb898b8477bbe66a6ce81cb1c36(frontier, G, unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, H, W, bc_update, d, nS0, paths, upd, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, ____frontier_36895_alt_36983_nnz_count_36987_local_42115, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_36895_alt_36983_nnz_count_36987_local_42115 = glam_release!(____frontier_36895_alt_36983_nnz_count_36987_local_42115, glam_args)
                        __frontier_36895_use_dense_37048 = glam_release!(__frontier_36895_use_dense_37048, glam_args)
                        ___frontier_36895_alt_36983_stored_37058 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
                        ___frontier_36895_alt_36983_stored_37059 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
                        ___frontier_36895_alt_36983_size_37060 = glam_size(__frontier_36895_alt_36983, 0)
                        ___frontier_36895_alt_36983_size_37061 = glam_size(__frontier_36895_alt_36983, 1)
                        __frontier_36895_use_dense_37048 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_36895_to_sparse_37062 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_to_sparse_37062, __frontier_36895_use_dense_37048, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8e795ea32398494daccfafb4bbc78087(___frontier_36895_alt_36983_stored_37058, ___frontier_36895_alt_36983_stored_37059, ___frontier_36895_alt_36983_size_37060, ___frontier_36895_alt_36983_size_37061, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_use_dense_37048, __frontier_36895_to_sparse_37062)
                        ___frontier_36895_alt_36983_size_37060 = glam_release!(___frontier_36895_alt_36983_size_37060, glam_args)
                        ___frontier_36895_alt_36983_size_37061 = glam_release!(___frontier_36895_alt_36983_size_37061, glam_args)
                        ___frontier_36895_alt_36983_stored_37058 = glam_release!(___frontier_36895_alt_36983_stored_37058, glam_args)
                        ___frontier_36895_alt_36983_stored_37059 = glam_release!(___frontier_36895_alt_36983_stored_37059, glam_args)
                        if __frontier_36895_to_sparse_37062[]
                            __frontier_36895_to_sparse_37062 = glam_release!(__frontier_36895_to_sparse_37062, glam_args)
                            _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                            _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37048, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b07e8823f61b48d19d25a94c461fd064(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_use_dense_37048, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                        else
                            __frontier_36895_to_sparse_37062 = glam_release!(__frontier_36895_to_sparse_37062, glam_args)
                        end
                    else
                        _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                        _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37048, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7cdeae464c2b4218be2a2e049cb90253(frontier, G, unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37048, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, H, W, bc_update, d, nS0, paths, upd, _frontier_36895, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(__frontier_36895_use_dense_37048, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_in_dense_36986)
                    __frontier_36895_use_dense_37048 = glam_release!(__frontier_36895_use_dense_37048, glam_args)
                else
                    _push_pull_condition_36918 = glam_release!(_push_pull_condition_36918, glam_args)
                    ___frontier_36895_alt_36983_size_37064 = glam_size(__frontier_36895_alt_36983, 0)
                    ___frontier_36895_alt_36983_size_37065 = glam_size(__frontier_36895_alt_36983, 1)
                    _frontier_stored_37066 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_37067 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 0)
                    __G_T_36906_size_37068 = glam_size(_G_T_36906, 0)
                    _unvisited_stored_37069 = glam_nnz(unvisited, _unvisited_nnz_count_36939, 1)
                    _frontier_stored_37070 = glam_dimension_size(frontier, 1)
                    _frontier_size_37072 = glam_size(frontier, 1)
                    __frontier_36895_est_37073 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_36895_use_dense_37063 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37063, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_69e48e4ff9a04e738c3b9e42ccd26205(_frontier_stored_37066, _unvisited_stored_37067, __G_T_36906_size_37068, _unvisited_stored_37069, _frontier_stored_37070, __G_T_36906_stored_37071, _frontier_size_37072, ___frontier_36895_alt_36983_size_37064, ___frontier_36895_alt_36983_size_37065, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_est_37073, __frontier_36895_use_dense_37063)
                    ___frontier_36895_alt_36983_size_37064 = glam_release!(___frontier_36895_alt_36983_size_37064, glam_args)
                    ___frontier_36895_alt_36983_size_37065 = glam_release!(___frontier_36895_alt_36983_size_37065, glam_args)
                    __G_T_36906_size_37068 = glam_release!(__G_T_36906_size_37068, glam_args)
                    __frontier_36895_est_37073 = glam_release!(__frontier_36895_est_37073, glam_args)
                    _frontier_size_37072 = glam_release!(_frontier_size_37072, glam_args)
                    _frontier_stored_37066 = glam_release!(_frontier_stored_37066, glam_args)
                    _frontier_stored_37070 = glam_release!(_frontier_stored_37070, glam_args)
                    _unvisited_stored_37067 = glam_release!(_unvisited_stored_37067, glam_args)
                    _unvisited_stored_37069 = glam_release!(_unvisited_stored_37069, glam_args)
                    if __frontier_36895_use_dense_37063[]
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
                        __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
                        __frontier_36895_alt_36983 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_36906, 0), ))
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_42558 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_36895_alt_36983_nnz_count_36987_local_42645 = Finch.Scalar{0, Int64}(0)
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_36895_alt_36983_nnz_count_36987, ) = kernel_e5dd24d3a4934a5f8a093c7d6be9223c(frontier, _G_T_36906, unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, upd, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, _short_circuit_42558, ____frontier_36895_alt_36983_nnz_count_36987_local_42645, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_36906, 0))
                        ____frontier_36895_alt_36983_nnz_count_36987_local_42645 = glam_release!(____frontier_36895_alt_36983_nnz_count_36987_local_42645, glam_args)
                        __frontier_36895_use_dense_37063 = glam_release!(__frontier_36895_use_dense_37063, glam_args)
                        _short_circuit_42558 = glam_release!(_short_circuit_42558, glam_args)
                        ___frontier_36895_alt_36983_stored_37074 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
                        ___frontier_36895_alt_36983_stored_37075 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
                        ___frontier_36895_alt_36983_size_37076 = glam_size(__frontier_36895_alt_36983, 0)
                        ___frontier_36895_alt_36983_size_37077 = glam_size(__frontier_36895_alt_36983, 1)
                        __frontier_36895_use_dense_37063 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_36895_to_sparse_37078 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_to_sparse_37078, __frontier_36895_use_dense_37063, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8e795ea32398494daccfafb4bbc78087(___frontier_36895_alt_36983_stored_37074, ___frontier_36895_alt_36983_stored_37075, ___frontier_36895_alt_36983_size_37076, ___frontier_36895_alt_36983_size_37077, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_use_dense_37063, __frontier_36895_to_sparse_37078)
                        ___frontier_36895_alt_36983_size_37076 = glam_release!(___frontier_36895_alt_36983_size_37076, glam_args)
                        ___frontier_36895_alt_36983_size_37077 = glam_release!(___frontier_36895_alt_36983_size_37077, glam_args)
                        ___frontier_36895_alt_36983_stored_37074 = glam_release!(___frontier_36895_alt_36983_stored_37074, glam_args)
                        ___frontier_36895_alt_36983_stored_37075 = glam_release!(___frontier_36895_alt_36983_stored_37075, glam_args)
                        if __frontier_36895_to_sparse_37078[]
                            __frontier_36895_to_sparse_37078 = glam_release!(__frontier_36895_to_sparse_37078, glam_args)
                            _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                            _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37063, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b07e8823f61b48d19d25a94c461fd064(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_use_dense_37063, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                        else
                            __frontier_36895_to_sparse_37078 = glam_release!(__frontier_36895_to_sparse_37078, glam_args)
                        end
                    else
                        _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                        _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_36906, 0), ))
                        _short_circuit_42648 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37063, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e8e40c7bf0fd4c0da96a6d7a4aa4042b(frontier, _G_T_36906, unvisited, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37063, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, upd, _frontier_36895, _short_circuit_42648, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_36906, 0))
                        _short_circuit_42648 = glam_release!(_short_circuit_42648, glam_args)
                    end
                    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(__frontier_36895_use_dense_37063, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_in_dense_36986)
                    __frontier_36895_use_dense_37063 = glam_release!(__frontier_36895_use_dense_37063, glam_args)
                end
            else
                _unvisited_use_dense_36961 = glam_release!(_unvisited_use_dense_36961, glam_args)
                _unvisited_stored_36908 = glam_dimension_size(_unvisited_alt_36935, 0)
                _frontier_stored_36909 = glam_dimension_size(frontier, 1)
                _G_size_36910 = glam_size(G, 0)
                _unvisited_stored_36912 = glam_dimension_size(_unvisited_alt_36935, 1)
                __G_T_36906_size_36913 = glam_size(_G_T_36906, 0)
                _frontier_size_36915 = glam_size(frontier, 1)
                _push_pull_cost_36916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_36917 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_36918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _push_pull_condition_36918, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_82a305bb872f4a21a1eae59dea442086(_frontier_stored_36907, _unvisited_stored_36908, _frontier_stored_36909, _G_size_36910, _G_stored_36911, _unvisited_stored_36912, __G_T_36906_size_36913, __G_T_36906_stored_36914, _frontier_size_36915, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_36916, _push_pull_cost_36917, _push_pull_condition_36918)
                __G_T_36906_size_36913 = glam_release!(__G_T_36906_size_36913, glam_args)
                _G_size_36910 = glam_release!(_G_size_36910, glam_args)
                _frontier_size_36915 = glam_release!(_frontier_size_36915, glam_args)
                _frontier_stored_36907 = glam_release!(_frontier_stored_36907, glam_args)
                _frontier_stored_36909 = glam_release!(_frontier_stored_36909, glam_args)
                _push_pull_cost_36916 = glam_release!(_push_pull_cost_36916, glam_args)
                _push_pull_cost_36917 = glam_release!(_push_pull_cost_36917, glam_args)
                _unvisited_stored_36908 = glam_release!(_unvisited_stored_36908, glam_args)
                _unvisited_stored_36912 = glam_release!(_unvisited_stored_36912, glam_args)
                if _push_pull_condition_36918[]
                    _push_pull_condition_36918 = glam_release!(_push_pull_condition_36918, glam_args)
                    ___frontier_36895_alt_36983_size_37080 = glam_size(__frontier_36895_alt_36983, 0)
                    ___frontier_36895_alt_36983_size_37081 = glam_size(__frontier_36895_alt_36983, 1)
                    _frontier_stored_37082 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_36935_size_37083 = glam_size(_unvisited_alt_36935, 0)
                    _frontier_stored_37084 = glam_dimension_size(frontier, 1)
                    _G_size_37085 = glam_size(G, 0)
                    __unvisited_alt_36935_stored_37087 = glam_dimension_size(_unvisited_alt_36935, 1)
                    __frontier_36895_est_37088 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_36895_use_dense_37079 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37079, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e9ea2e5d971b4056b95d40b1784b77f4(_frontier_stored_37082, __unvisited_alt_36935_size_37083, _frontier_stored_37084, _G_size_37085, _G_stored_37086, __unvisited_alt_36935_stored_37087, ___frontier_36895_alt_36983_size_37080, ___frontier_36895_alt_36983_size_37081, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_est_37088, __frontier_36895_use_dense_37079)
                    ___frontier_36895_alt_36983_size_37080 = glam_release!(___frontier_36895_alt_36983_size_37080, glam_args)
                    ___frontier_36895_alt_36983_size_37081 = glam_release!(___frontier_36895_alt_36983_size_37081, glam_args)
                    __frontier_36895_est_37088 = glam_release!(__frontier_36895_est_37088, glam_args)
                    __unvisited_alt_36935_size_37083 = glam_release!(__unvisited_alt_36935_size_37083, glam_args)
                    __unvisited_alt_36935_stored_37087 = glam_release!(__unvisited_alt_36935_stored_37087, glam_args)
                    _G_size_37085 = glam_release!(_G_size_37085, glam_args)
                    _frontier_stored_37082 = glam_release!(_frontier_stored_37082, glam_args)
                    _frontier_stored_37084 = glam_release!(_frontier_stored_37084, glam_args)
                    if __frontier_36895_use_dense_37079[]
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
                        __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
                        __frontier_36895_alt_36983 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_36895_alt_36983_nnz_count_36987_local_43274 = Finch.Scalar{0, Int64}(0)
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_36895_alt_36983_nnz_count_36987, ) = kernel_a1a188f446cc485e9d393c7497094851(frontier, G, _unvisited_alt_36935, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_in_dense_36938, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, ____frontier_36895_alt_36983_nnz_count_36987_local_43274, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_36895_alt_36983_nnz_count_36987_local_43274 = glam_release!(____frontier_36895_alt_36983_nnz_count_36987_local_43274, glam_args)
                        __frontier_36895_use_dense_37079 = glam_release!(__frontier_36895_use_dense_37079, glam_args)
                        ___frontier_36895_alt_36983_stored_37089 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
                        ___frontier_36895_alt_36983_stored_37090 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
                        ___frontier_36895_alt_36983_size_37091 = glam_size(__frontier_36895_alt_36983, 0)
                        ___frontier_36895_alt_36983_size_37092 = glam_size(__frontier_36895_alt_36983, 1)
                        __frontier_36895_use_dense_37079 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_36895_to_sparse_37093 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_to_sparse_37093, __frontier_36895_use_dense_37079, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8e795ea32398494daccfafb4bbc78087(___frontier_36895_alt_36983_stored_37089, ___frontier_36895_alt_36983_stored_37090, ___frontier_36895_alt_36983_size_37091, ___frontier_36895_alt_36983_size_37092, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_use_dense_37079, __frontier_36895_to_sparse_37093)
                        ___frontier_36895_alt_36983_size_37091 = glam_release!(___frontier_36895_alt_36983_size_37091, glam_args)
                        ___frontier_36895_alt_36983_size_37092 = glam_release!(___frontier_36895_alt_36983_size_37092, glam_args)
                        ___frontier_36895_alt_36983_stored_37089 = glam_release!(___frontier_36895_alt_36983_stored_37089, glam_args)
                        ___frontier_36895_alt_36983_stored_37090 = glam_release!(___frontier_36895_alt_36983_stored_37090, glam_args)
                        if __frontier_36895_to_sparse_37093[]
                            __frontier_36895_to_sparse_37093 = glam_release!(__frontier_36895_to_sparse_37093, glam_args)
                            _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                            _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37079, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b07e8823f61b48d19d25a94c461fd064(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_use_dense_37079, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                        else
                            __frontier_36895_to_sparse_37093 = glam_release!(__frontier_36895_to_sparse_37093, glam_args)
                        end
                    else
                        _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                        _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37079, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89ed919f31b2450ba628bcbdb9a72a11(frontier, G, _unvisited_alt_36935, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37079, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_in_dense_36938, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_36895, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(__frontier_36895_use_dense_37079, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_in_dense_36986)
                    __frontier_36895_use_dense_37079 = glam_release!(__frontier_36895_use_dense_37079, glam_args)
                else
                    _push_pull_condition_36918 = glam_release!(_push_pull_condition_36918, glam_args)
                    ___frontier_36895_alt_36983_size_37095 = glam_size(__frontier_36895_alt_36983, 0)
                    ___frontier_36895_alt_36983_size_37096 = glam_size(__frontier_36895_alt_36983, 1)
                    _frontier_stored_37097 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_36935_size_37098 = glam_size(_unvisited_alt_36935, 0)
                    __G_T_36906_size_37099 = glam_size(_G_T_36906, 0)
                    __unvisited_alt_36935_stored_37100 = glam_dimension_size(_unvisited_alt_36935, 1)
                    _frontier_stored_37101 = glam_dimension_size(frontier, 1)
                    _frontier_size_37103 = glam_size(frontier, 1)
                    __frontier_36895_est_37104 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_36895_use_dense_37094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37094, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e13c64363bc6421ba04a3862d71adc6e(_frontier_stored_37097, __unvisited_alt_36935_size_37098, __G_T_36906_size_37099, __unvisited_alt_36935_stored_37100, _frontier_stored_37101, __G_T_36906_stored_37102, _frontier_size_37103, ___frontier_36895_alt_36983_size_37095, ___frontier_36895_alt_36983_size_37096, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_est_37104, __frontier_36895_use_dense_37094)
                    ___frontier_36895_alt_36983_size_37095 = glam_release!(___frontier_36895_alt_36983_size_37095, glam_args)
                    ___frontier_36895_alt_36983_size_37096 = glam_release!(___frontier_36895_alt_36983_size_37096, glam_args)
                    __G_T_36906_size_37099 = glam_release!(__G_T_36906_size_37099, glam_args)
                    __frontier_36895_est_37104 = glam_release!(__frontier_36895_est_37104, glam_args)
                    __unvisited_alt_36935_size_37098 = glam_release!(__unvisited_alt_36935_size_37098, glam_args)
                    __unvisited_alt_36935_stored_37100 = glam_release!(__unvisited_alt_36935_stored_37100, glam_args)
                    _frontier_size_37103 = glam_release!(_frontier_size_37103, glam_args)
                    _frontier_stored_37097 = glam_release!(_frontier_stored_37097, glam_args)
                    _frontier_stored_37101 = glam_release!(_frontier_stored_37101, glam_args)
                    if __frontier_36895_use_dense_37094[]
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
                        __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
                        __frontier_36895_alt_36983 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_36906, 0), ))
                        ___frontier_36895_alt_36983_nnz_count_36987 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_43717 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_36895_alt_36983_nnz_count_36987_local_43804 = Finch.Scalar{0, Int64}(0)
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_36895_alt_36983_nnz_count_36987, ) = kernel_def41c49acc347c49a17f946fcf1d4c2(frontier, _G_T_36906, _unvisited_alt_36935, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, _short_circuit_43717, ____frontier_36895_alt_36983_nnz_count_36987_local_43804, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_36906, 0))
                        ____frontier_36895_alt_36983_nnz_count_36987_local_43804 = glam_release!(____frontier_36895_alt_36983_nnz_count_36987_local_43804, glam_args)
                        __frontier_36895_use_dense_37094 = glam_release!(__frontier_36895_use_dense_37094, glam_args)
                        _short_circuit_43717 = glam_release!(_short_circuit_43717, glam_args)
                        ___frontier_36895_alt_36983_stored_37105 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
                        ___frontier_36895_alt_36983_stored_37106 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
                        ___frontier_36895_alt_36983_size_37107 = glam_size(__frontier_36895_alt_36983, 0)
                        ___frontier_36895_alt_36983_size_37108 = glam_size(__frontier_36895_alt_36983, 1)
                        __frontier_36895_use_dense_37094 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_36895_to_sparse_37109 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_to_sparse_37109, __frontier_36895_use_dense_37094, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8e795ea32398494daccfafb4bbc78087(___frontier_36895_alt_36983_stored_37105, ___frontier_36895_alt_36983_stored_37106, ___frontier_36895_alt_36983_size_37107, ___frontier_36895_alt_36983_size_37108, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_use_dense_37094, __frontier_36895_to_sparse_37109)
                        ___frontier_36895_alt_36983_size_37107 = glam_release!(___frontier_36895_alt_36983_size_37107, glam_args)
                        ___frontier_36895_alt_36983_size_37108 = glam_release!(___frontier_36895_alt_36983_size_37108, glam_args)
                        ___frontier_36895_alt_36983_stored_37105 = glam_release!(___frontier_36895_alt_36983_stored_37105, glam_args)
                        ___frontier_36895_alt_36983_stored_37106 = glam_release!(___frontier_36895_alt_36983_stored_37106, glam_args)
                        if __frontier_36895_to_sparse_37109[]
                            __frontier_36895_to_sparse_37109 = glam_release!(__frontier_36895_to_sparse_37109, glam_args)
                            _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                            _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37094, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b07e8823f61b48d19d25a94c461fd064(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_use_dense_37094, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_36895, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                        else
                            __frontier_36895_to_sparse_37109 = glam_release!(__frontier_36895_to_sparse_37109, glam_args)
                        end
                    else
                        _frontier_36895 = glam_release!(_frontier_36895, glam_args)
                        _frontier_36895 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_36906, 0), ))
                        _short_circuit_43807 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37094, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_856729106b9941bc933c06dd6fc2fc67(frontier, _G_T_36906, _unvisited_alt_36935, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_use_dense_37094, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_36895, _short_circuit_43807, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_36906, 0))
                        _short_circuit_43807 = glam_release!(_short_circuit_43807, glam_args)
                    end
                    __frontier_36895_in_dense_36986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_12e9a8ecc7ae45f5b3fa925350be0eaa(__frontier_36895_use_dense_37094, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_36895_in_dense_36986)
                    __frontier_36895_use_dense_37094 = glam_release!(__frontier_36895_use_dense_37094, glam_args)
                end
            end
        end
        __frontier_alt_36919_size_36925 = glam_size(_frontier_alt_36919, 0)
        __frontier_alt_36919_size_36926 = glam_size(_frontier_alt_36919, 1)
        if __frontier_36895_in_dense_36986[]
            __frontier_36895_stored_36927 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 0)
            __frontier_36895_stored_36928 = glam_nnz(__frontier_36895_alt_36983, ___frontier_36895_alt_36983_nnz_count_36987, 1)
            _frontier_est_36929 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_36924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_016b437f5b4d49a58e4892370b6e550e(__frontier_36895_stored_36927, __frontier_36895_stored_36928, __frontier_alt_36919_size_36925, __frontier_alt_36919_size_36926, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_36929, _frontier_use_dense_36924)
            __frontier_36895_stored_36927 = glam_release!(__frontier_36895_stored_36927, glam_args)
            __frontier_36895_stored_36928 = glam_release!(__frontier_36895_stored_36928, glam_args)
            __frontier_alt_36919_size_36925 = glam_release!(__frontier_alt_36919_size_36925, glam_args)
            __frontier_alt_36919_size_36926 = glam_release!(__frontier_alt_36919_size_36926, glam_args)
            _frontier_est_36929 = glam_release!(_frontier_est_36929, glam_args)
            if _frontier_use_dense_36924[]
                __frontier_alt_36919_nnz_count_36923 = glam_release!(__frontier_alt_36919_nnz_count_36923, glam_args)
                _frontier_alt_36919 = glam_release!(_frontier_alt_36919, glam_args)
                _frontier_alt_36919 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                __frontier_alt_36919_nnz_count_36923 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_36919_nnz_count_36923_local_44414 = Finch.Scalar{0, Int64}(0)
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_36919_nnz_count_36923, ) = kernel_602d8ad55a824af3a853458826304cbc(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, ___frontier_alt_36919_nnz_count_36923_local_44414, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                ___frontier_alt_36919_nnz_count_36923_local_44414 = glam_release!(___frontier_alt_36919_nnz_count_36923_local_44414, glam_args)
                _frontier_use_dense_36924 = glam_release!(_frontier_use_dense_36924, glam_args)
                __frontier_alt_36919_stored_36930 = glam_nnz(_frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, 0)
                __frontier_alt_36919_stored_36931 = glam_nnz(_frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, 1)
                __frontier_alt_36919_size_36932 = glam_size(_frontier_alt_36919, 0)
                __frontier_alt_36919_size_36933 = glam_size(_frontier_alt_36919, 1)
                _frontier_use_dense_36924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_36934 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_to_sparse_36934, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_699b469aae794c96a30224e8b12c162f(__frontier_alt_36919_stored_36930, __frontier_alt_36919_stored_36931, __frontier_alt_36919_size_36932, __frontier_alt_36919_size_36933, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_36924, _frontier_to_sparse_36934)
                __frontier_alt_36919_size_36932 = glam_release!(__frontier_alt_36919_size_36932, glam_args)
                __frontier_alt_36919_size_36933 = glam_release!(__frontier_alt_36919_size_36933, glam_args)
                __frontier_alt_36919_stored_36930 = glam_release!(__frontier_alt_36919_stored_36930, glam_args)
                __frontier_alt_36919_stored_36931 = glam_release!(__frontier_alt_36919_stored_36931, glam_args)
                if _frontier_to_sparse_36934[]
                    _frontier_to_sparse_36934 = glam_release!(_frontier_to_sparse_36934, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6932a4e5ac56419783041674e858b9a4(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
                else
                    _frontier_to_sparse_36934 = glam_release!(_frontier_to_sparse_36934, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1), ))
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6932a4e5ac56419783041674e858b9a4(__frontier_36895_alt_36983, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_36895_alt_36983, 0), finch_size(__frontier_36895_alt_36983, 1))
            end
        else
            __frontier_36895_stored_36927 = glam_dimension_size(_frontier_36895, 0)
            __frontier_36895_stored_36928 = glam_dimension_size(_frontier_36895, 1)
            _frontier_est_36929 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_36924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_016b437f5b4d49a58e4892370b6e550e(__frontier_36895_stored_36927, __frontier_36895_stored_36928, __frontier_alt_36919_size_36925, __frontier_alt_36919_size_36926, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_36929, _frontier_use_dense_36924)
            __frontier_36895_stored_36927 = glam_release!(__frontier_36895_stored_36927, glam_args)
            __frontier_36895_stored_36928 = glam_release!(__frontier_36895_stored_36928, glam_args)
            __frontier_alt_36919_size_36925 = glam_release!(__frontier_alt_36919_size_36925, glam_args)
            __frontier_alt_36919_size_36926 = glam_release!(__frontier_alt_36919_size_36926, glam_args)
            _frontier_est_36929 = glam_release!(_frontier_est_36929, glam_args)
            if _frontier_use_dense_36924[]
                __frontier_alt_36919_nnz_count_36923 = glam_release!(__frontier_alt_36919_nnz_count_36923, glam_args)
                _frontier_alt_36919 = glam_release!(_frontier_alt_36919, glam_args)
                _frontier_alt_36919 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_36895, 0), finch_size(_frontier_36895, 1), ))
                __frontier_alt_36919_nnz_count_36923 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_36919_nnz_count_36923_local_44858 = Finch.Scalar{0, Int64}(0)
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_36919_nnz_count_36923, ) = kernel_b55e31bd9ce04eb4ad8ae1e703fec341(_frontier_36895, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, ___frontier_alt_36919_nnz_count_36923_local_44858, finch_size(_frontier_36895, 0), finch_size(_frontier_36895, 1))
                ___frontier_alt_36919_nnz_count_36923_local_44858 = glam_release!(___frontier_alt_36919_nnz_count_36923_local_44858, glam_args)
                _frontier_use_dense_36924 = glam_release!(_frontier_use_dense_36924, glam_args)
                __frontier_alt_36919_stored_36930 = glam_nnz(_frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, 0)
                __frontier_alt_36919_stored_36931 = glam_nnz(_frontier_alt_36919, __frontier_alt_36919_nnz_count_36923, 1)
                __frontier_alt_36919_size_36932 = glam_size(_frontier_alt_36919, 0)
                __frontier_alt_36919_size_36933 = glam_size(_frontier_alt_36919, 1)
                _frontier_use_dense_36924 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_36934 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_to_sparse_36934, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_699b469aae794c96a30224e8b12c162f(__frontier_alt_36919_stored_36930, __frontier_alt_36919_stored_36931, __frontier_alt_36919_size_36932, __frontier_alt_36919_size_36933, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_36924, _frontier_to_sparse_36934)
                __frontier_alt_36919_size_36932 = glam_release!(__frontier_alt_36919_size_36932, glam_args)
                __frontier_alt_36919_size_36933 = glam_release!(__frontier_alt_36919_size_36933, glam_args)
                __frontier_alt_36919_stored_36930 = glam_release!(__frontier_alt_36919_stored_36930, glam_args)
                __frontier_alt_36919_stored_36931 = glam_release!(__frontier_alt_36919_stored_36931, glam_args)
                if _frontier_to_sparse_36934[]
                    _frontier_to_sparse_36934 = glam_release!(_frontier_to_sparse_36934, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1), ))
                    (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ccabaf8c439d447d86a31ee4d26f7199(_frontier_alt_36919, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1))
                else
                    _frontier_to_sparse_36934 = glam_release!(_frontier_to_sparse_36934, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_36895, 0), finch_size(_frontier_36895, 1), ))
                (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ece97cc1124d4324ad79d957979bf41a(_frontier_36895, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_alt_36919, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_36895, 0), finch_size(_frontier_36895, 1))
            end
        end
        _frontier_in_dense_36922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _frontier_use_dense_36924, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1b24ded565674f09a622f683afda392e(_frontier_use_dense_36924, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_36922)
        if _frontier_use_dense_36924[]
            _frontier_use_dense_36924 = glam_release!(_frontier_use_dense_36924, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_45211 = Finch.Scalar{false, Bool}(false)
            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_07318c7e23bb4de1b35bd696c6694130(_frontier_alt_36919, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_45211, finch_size(_frontier_alt_36919, 0), finch_size(_frontier_alt_36919, 1))
            _nonempty_local_45211 = glam_release!(_nonempty_local_45211, glam_args)
        else
            _frontier_use_dense_36924 = glam_release!(_frontier_use_dense_36924, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_45301 = Finch.Scalar{false, Bool}(false)
            (__G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_604e49a6e51844b2a5481f0684d04f5d(frontier, __G_T_36906_stored_36914, __G_T_36906_stored_37011, __G_T_36906_stored_37041, __G_T_36906_stored_37071, __G_T_36906_stored_37102, __frontier_36895_alt_36983, __frontier_36895_in_dense_36986, _G_T_36906, _G_stored_36911, _G_stored_36995, _G_stored_37025, _G_stored_37055, _G_stored_37086, _frontier_36895, _frontier_alt_36919, _frontier_in_dense_36922, _unvisited_alt_36935, _unvisited_in_dense_36938, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_45301, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_45301 = glam_release!(_nonempty_local_45301, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_36895_alt_36983_nnz_count_36987 = glam_release!(___frontier_36895_alt_36983_nnz_count_36987, glam_args)
    __G_T_36906_stored_36914 = glam_release!(__G_T_36906_stored_36914, glam_args)
    __G_T_36906_stored_37011 = glam_release!(__G_T_36906_stored_37011, glam_args)
    __G_T_36906_stored_37041 = glam_release!(__G_T_36906_stored_37041, glam_args)
    __G_T_36906_stored_37071 = glam_release!(__G_T_36906_stored_37071, glam_args)
    __G_T_36906_stored_37102 = glam_release!(__G_T_36906_stored_37102, glam_args)
    __frontier_36895_alt_36983 = glam_release!(__frontier_36895_alt_36983, glam_args)
    __frontier_alt_36919_nnz_count_36923 = glam_release!(__frontier_alt_36919_nnz_count_36923, glam_args)
    _G_T_36906 = glam_release!(_G_T_36906, glam_args)
    _G_stored_36911 = glam_release!(_G_stored_36911, glam_args)
    _G_stored_36995 = glam_release!(_G_stored_36995, glam_args)
    _G_stored_37025 = glam_release!(_G_stored_37025, glam_args)
    _G_stored_37055 = glam_release!(_G_stored_37055, glam_args)
    _G_stored_37086 = glam_release!(_G_stored_37086, glam_args)
    _frontier_36895 = glam_release!(_frontier_36895, glam_args)
    _frontier_alt_36919 = glam_release!(_frontier_alt_36919, glam_args)
    _unvisited_alt_36935 = glam_release!(_unvisited_alt_36935, glam_args)
    _unvisited_nnz_count_36939 = glam_release!(_unvisited_nnz_count_36939, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_36922[]
        _frontier_in_dense_36922 = glam_release!(_frontier_in_dense_36922, glam_args)
    else
        _frontier_in_dense_36922 = glam_release!(_frontier_in_dense_36922, glam_args)
    end
    _unvisited_in_alt_36982 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_36895_in_dense_36986, _unvisited_in_alt_36982, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ccb0eed71dcc47fda0aa86be34889702(_unvisited_in_dense_36938, __frontier_36895_in_dense_36986, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_36982)
    _unvisited_in_dense_36938 = glam_release!(_unvisited_in_dense_36938, glam_args)
    if _unvisited_in_alt_36982[]
        _unvisited_in_alt_36982 = glam_release!(_unvisited_in_alt_36982, glam_args)
    else
        _unvisited_in_alt_36982 = glam_release!(_unvisited_in_alt_36982, glam_args)
    end
    if __frontier_36895_in_dense_36986[]
        __frontier_36895_in_dense_36986 = glam_release!(__frontier_36895_in_dense_36986, glam_args)
    else
        __frontier_36895_in_dense_36986 = glam_release!(__frontier_36895_in_dense_36986, glam_args)
    end
    _condition_36903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_36903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a2b7ee5a4b0f44e68c7c3f614d301f10(bc_update, d, G, H, W, nS0, paths, upd, _condition_36903, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_37111 = glam_size(W, 0)
    _init_arg_37112 = glam_size(W, 1)
    _W_alt_37110 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_37111[]) * Int(_init_arg_37112[]))), Int(_init_arg_37112[])), Int(_init_arg_37111[])))
    _init_arg_37111 = glam_release!(_init_arg_37111, glam_args)
    _init_arg_37112 = glam_release!(_init_arg_37112, glam_args)
    __W_alt_37110_nnz_count_37114 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_37110_nnz_count_37114 = glam_release!(__W_alt_37110_nnz_count_37114, glam_args)
    _W_in_dense_37113 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_37110, _W_in_dense_37113, _condition_36903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_30f8bcc314be415b842e7b6cc5de82f4(_W_alt_37110, _condition_36903, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_37113)
    _init_arg_37127 = glam_size(upd, 0)
    _init_arg_37128 = glam_size(upd, 1)
    _upd_alt_37126 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_37127[]) * Int(_init_arg_37128[]))), Int(_init_arg_37128[])), Int(_init_arg_37127[])))
    _init_arg_37127 = glam_release!(_init_arg_37127, glam_args)
    _init_arg_37128 = glam_release!(_init_arg_37128, glam_args)
    __upd_alt_37126_nnz_count_37130 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_37126_nnz_count_37130 = glam_release!(__upd_alt_37126_nnz_count_37130, glam_args)
    _upd_in_dense_37129 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_37110, _W_in_dense_37113, _condition_36903, _upd_alt_37126, _upd_in_dense_37129, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4346a13baa59483485e458c76e964209(_W_alt_37110, _W_in_dense_37113, _condition_36903, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_37129)
    while _condition_36903[]
        _condition_36903 = glam_release!(_condition_36903, glam_args)
        _H_size_36890 = glam_size(H, 1)
        _W_in_dense_37113 = glam_release!(_W_in_dense_37113, glam_args)
        _upd_in_dense_37129 = glam_release!(_upd_in_dense_37129, glam_args)
        _H_size_36891 = glam_size(H, 2)
        _H_slice_36889 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_36891[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_36890[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_36890[])))
        _init_arg_36904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_36904_local_45501 = Finch.Scalar{0, Int64}(0)
        (_H_size_36890, _H_size_36891, _H_slice_36889, _W_alt_37110, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_82c67f3579ef4c9a9f8b737a3661c94b(d, _H_slice_36889, H, _H_size_36890, _H_size_36891, _W_alt_37110, _upd_alt_37126, G, W, bc_update, nS0, paths, upd, _init_arg_36904, __init_arg_36904_local_45501, finch_size(H, 1), finch_size(H, 2))
        __init_arg_36904_local_45501 = glam_release!(__init_arg_36904_local_45501, glam_args)
        _init_arg_36904 = glam_release!(_init_arg_36904, glam_args)
        __W_alt_37110_size_37116 = glam_size(_W_alt_37110, 0)
        __W_alt_37110_size_37117 = glam_size(_W_alt_37110, 1)
        __H_slice_36889_stored_37118 = glam_dimension_size(_H_slice_36889, 0)
        __H_slice_36889_stored_37119 = glam_dimension_size(_H_slice_36889, 1)
        _W_est_37120 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_37115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_36890, _H_size_36891, _H_slice_36889, _W_alt_37110, _W_use_dense_37115, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9c81adb8d6624bcab9366e240315272f(__H_slice_36889_stored_37118, __H_slice_36889_stored_37119, __W_alt_37110_size_37116, __W_alt_37110_size_37117, _H_size_36890, _H_size_36891, _H_slice_36889, _W_alt_37110, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _W_est_37120, _W_use_dense_37115)
        __H_slice_36889_stored_37118 = glam_release!(__H_slice_36889_stored_37118, glam_args)
        __H_slice_36889_stored_37119 = glam_release!(__H_slice_36889_stored_37119, glam_args)
        __W_alt_37110_size_37116 = glam_release!(__W_alt_37110_size_37116, glam_args)
        __W_alt_37110_size_37117 = glam_release!(__W_alt_37110_size_37117, glam_args)
        _W_est_37120 = glam_release!(_W_est_37120, glam_args)
        if _W_use_dense_37115[]
            _W_alt_37110 = glam_release!(_W_alt_37110, glam_args)
            _W_alt_37110 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_36889, 0), finch_size(_H_slice_36889, 1), ))
            __W_alt_37110_nnz_count_37114 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_37110_nnz_count_37114_local_45610 = Finch.Scalar{0, Int64}(0)
            (_H_size_36890, _H_size_36891, _W_alt_37110, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_37110_nnz_count_37114, ) = kernel_3e8fc5db9a7b463586772a60bf75f2dd(_H_slice_36889, bc_update, paths, _H_size_36890, _H_size_36891, _upd_alt_37126, G, H, W, d, nS0, upd, _W_alt_37110, __W_alt_37110_nnz_count_37114, ___W_alt_37110_nnz_count_37114_local_45610, finch_size(_H_slice_36889, 0), finch_size(_H_slice_36889, 1))
            ___W_alt_37110_nnz_count_37114_local_45610 = glam_release!(___W_alt_37110_nnz_count_37114_local_45610, glam_args)
            _H_slice_36889 = glam_release!(_H_slice_36889, glam_args)
            _W_use_dense_37115 = glam_release!(_W_use_dense_37115, glam_args)
            __W_alt_37110_stored_37121 = glam_nnz(_W_alt_37110, __W_alt_37110_nnz_count_37114, 0)
            __W_alt_37110_stored_37122 = glam_nnz(_W_alt_37110, __W_alt_37110_nnz_count_37114, 1)
            __W_alt_37110_nnz_count_37114 = glam_release!(__W_alt_37110_nnz_count_37114, glam_args)
            __W_alt_37110_size_37123 = glam_size(_W_alt_37110, 0)
            __W_alt_37110_size_37124 = glam_size(_W_alt_37110, 1)
            _W_use_dense_37115 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_37125 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_36890, _H_size_36891, _W_alt_37110, _W_to_sparse_37125, _W_use_dense_37115, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9e9759edc99f4143a325ece4fb5911dd(__W_alt_37110_stored_37121, __W_alt_37110_stored_37122, __W_alt_37110_size_37123, __W_alt_37110_size_37124, _H_size_36890, _H_size_36891, _W_alt_37110, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_37115, _W_to_sparse_37125)
            __W_alt_37110_size_37123 = glam_release!(__W_alt_37110_size_37123, glam_args)
            __W_alt_37110_size_37124 = glam_release!(__W_alt_37110_size_37124, glam_args)
            __W_alt_37110_stored_37121 = glam_release!(__W_alt_37110_stored_37121, glam_args)
            __W_alt_37110_stored_37122 = glam_release!(__W_alt_37110_stored_37122, glam_args)
            if _W_to_sparse_37125[]
                _W_to_sparse_37125 = glam_release!(_W_to_sparse_37125, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_37110, 0), finch_size(_W_alt_37110, 1), ))
                (_H_size_36890, _H_size_36891, _W_alt_37110, _W_use_dense_37115, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0a8bede1600049d6932d6cce4c8136e2(_W_alt_37110, _H_size_36890, _H_size_36891, _W_use_dense_37115, _upd_alt_37126, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_37110, 0), finch_size(_W_alt_37110, 1))
            else
                _W_to_sparse_37125 = glam_release!(_W_to_sparse_37125, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_36889, 0), finch_size(_H_slice_36889, 1), ))
            (_H_size_36890, _H_size_36891, _W_alt_37110, _W_use_dense_37115, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0d836b2d0a944e4bb1da1d8f62a5e045(_H_slice_36889, bc_update, paths, _H_size_36890, _H_size_36891, _W_alt_37110, _W_use_dense_37115, _upd_alt_37126, G, H, d, nS0, upd, W, finch_size(_H_slice_36889, 0), finch_size(_H_slice_36889, 1))
            _H_slice_36889 = glam_release!(_H_slice_36889, glam_args)
        end
        _W_in_dense_37113 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_36890, _H_size_36891, _W_alt_37110, _W_in_dense_37113, _W_use_dense_37115, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4e3e03ef6ab84adcab9e35584ab6c8a3(_W_use_dense_37115, _H_size_36890, _H_size_36891, _W_alt_37110, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_37113)
        _H_slice_36892 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_36891[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_36890[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_36890[])))
        _H_size_36890 = glam_release!(_H_size_36890, glam_args)
        _H_size_36891 = glam_release!(_H_size_36891, glam_args)
        _init_arg_36905 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_36905_local_45854 = Finch.Scalar{0, Int64}(0)
        (_H_slice_36892, _W_alt_37110, _W_in_dense_37113, _W_use_dense_37115, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_30fd0752e91149d8961a3a9d2349f3f3(d, _H_slice_36892, H, _W_alt_37110, _W_in_dense_37113, _W_use_dense_37115, _upd_alt_37126, G, W, bc_update, nS0, paths, upd, _init_arg_36905, __init_arg_36905_local_45854, finch_size(H, 1), finch_size(H, 2))
        __init_arg_36905_local_45854 = glam_release!(__init_arg_36905_local_45854, glam_args)
        _init_arg_36905 = glam_release!(_init_arg_36905, glam_args)
        if _W_use_dense_37115[]
            _W_use_dense_37115 = glam_release!(_W_use_dense_37115, glam_args)
            __upd_alt_37126_size_37132 = glam_size(_upd_alt_37126, 0)
            __upd_alt_37126_size_37133 = glam_size(_upd_alt_37126, 1)
            __H_slice_36892_stored_37134 = glam_dimension_size(_H_slice_36892, 0)
            __H_slice_36892_stored_37135 = glam_dimension_size(_H_slice_36892, 1)
            _upd_est_37136 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_37131 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_36892, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_use_dense_37131, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ee7cec8ed11a4ac18c91cb2a500001ee(__H_slice_36892_stored_37134, __H_slice_36892_stored_37135, __upd_alt_37126_size_37132, __upd_alt_37126_size_37133, _H_slice_36892, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_37136, _upd_use_dense_37131)
            __H_slice_36892_stored_37134 = glam_release!(__H_slice_36892_stored_37134, glam_args)
            __H_slice_36892_stored_37135 = glam_release!(__H_slice_36892_stored_37135, glam_args)
            __upd_alt_37126_size_37132 = glam_release!(__upd_alt_37126_size_37132, glam_args)
            __upd_alt_37126_size_37133 = glam_release!(__upd_alt_37126_size_37133, glam_args)
            _upd_est_37136 = glam_release!(_upd_est_37136, glam_args)
            if _upd_use_dense_37131[]
                _upd_alt_37126 = glam_release!(_upd_alt_37126, glam_args)
                _upd_alt_37126 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_36892, 0), finch_size(_H_slice_36892, 1), ))
                __upd_alt_37126_nnz_count_37130 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_37126_nnz_count_37130_local_45962 = Finch.Scalar{0, Int64}(0)
                (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_37126_nnz_count_37130, ) = kernel_5deec718f66247b299e4477b236bfcb7(_H_slice_36892, G, _W_alt_37110, _W_in_dense_37113, H, W, bc_update, d, nS0, paths, upd, _upd_alt_37126, __upd_alt_37126_nnz_count_37130, ___upd_alt_37126_nnz_count_37130_local_45962, finch_size(_H_slice_36892, 0), finch_size(_H_slice_36892, 1), finch_size(G, 1))
                ___upd_alt_37126_nnz_count_37130_local_45962 = glam_release!(___upd_alt_37126_nnz_count_37130_local_45962, glam_args)
                _H_slice_36892 = glam_release!(_H_slice_36892, glam_args)
                _upd_use_dense_37131 = glam_release!(_upd_use_dense_37131, glam_args)
                __upd_alt_37126_stored_37137 = glam_nnz(_upd_alt_37126, __upd_alt_37126_nnz_count_37130, 0)
                __upd_alt_37126_stored_37138 = glam_nnz(_upd_alt_37126, __upd_alt_37126_nnz_count_37130, 1)
                __upd_alt_37126_nnz_count_37130 = glam_release!(__upd_alt_37126_nnz_count_37130, glam_args)
                __upd_alt_37126_size_37139 = glam_size(_upd_alt_37126, 0)
                __upd_alt_37126_size_37140 = glam_size(_upd_alt_37126, 1)
                _upd_use_dense_37131 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_37141 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_to_sparse_37141, _upd_use_dense_37131, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_344bd28822df46a5af5f6e5e94f5c5bb(__upd_alt_37126_stored_37137, __upd_alt_37126_stored_37138, __upd_alt_37126_size_37139, __upd_alt_37126_size_37140, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_37131, _upd_to_sparse_37141)
                __upd_alt_37126_size_37139 = glam_release!(__upd_alt_37126_size_37139, glam_args)
                __upd_alt_37126_size_37140 = glam_release!(__upd_alt_37126_size_37140, glam_args)
                __upd_alt_37126_stored_37137 = glam_release!(__upd_alt_37126_stored_37137, glam_args)
                __upd_alt_37126_stored_37138 = glam_release!(__upd_alt_37126_stored_37138, glam_args)
                if _upd_to_sparse_37141[]
                    _upd_to_sparse_37141 = glam_release!(_upd_to_sparse_37141, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_37126, 0), finch_size(_upd_alt_37126, 1), ))
                    (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_use_dense_37131, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7e3b898c31b04dfeb0bb7a1cf8f220ee(_upd_alt_37126, _W_alt_37110, _W_in_dense_37113, _upd_use_dense_37131, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_37126, 0), finch_size(_upd_alt_37126, 1))
                else
                    _upd_to_sparse_37141 = glam_release!(_upd_to_sparse_37141, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_36892, 0), finch_size(_H_slice_36892, 1), ))
                (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_use_dense_37131, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0a5d0fa2819b4ad69a98f592b93a8912(_H_slice_36892, G, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_use_dense_37131, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_36892, 0), finch_size(_H_slice_36892, 1), finch_size(G, 1))
                _H_slice_36892 = glam_release!(_H_slice_36892, glam_args)
            end
            _upd_in_dense_37129 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_in_dense_37129, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_358b3f19f0564710a34bf0cb45407920(_upd_use_dense_37131, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_37129)
            _upd_use_dense_37131 = glam_release!(_upd_use_dense_37131, glam_args)
        else
            _W_use_dense_37115 = glam_release!(_W_use_dense_37115, glam_args)
            __upd_alt_37126_size_37143 = glam_size(_upd_alt_37126, 0)
            __upd_alt_37126_size_37144 = glam_size(_upd_alt_37126, 1)
            __H_slice_36892_stored_37145 = glam_dimension_size(_H_slice_36892, 0)
            __H_slice_36892_stored_37146 = glam_dimension_size(_H_slice_36892, 1)
            _upd_est_37147 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_37142 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_36892, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_use_dense_37142, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ee7cec8ed11a4ac18c91cb2a500001ee(__H_slice_36892_stored_37145, __H_slice_36892_stored_37146, __upd_alt_37126_size_37143, __upd_alt_37126_size_37144, _H_slice_36892, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_37147, _upd_use_dense_37142)
            __H_slice_36892_stored_37145 = glam_release!(__H_slice_36892_stored_37145, glam_args)
            __H_slice_36892_stored_37146 = glam_release!(__H_slice_36892_stored_37146, glam_args)
            __upd_alt_37126_size_37143 = glam_release!(__upd_alt_37126_size_37143, glam_args)
            __upd_alt_37126_size_37144 = glam_release!(__upd_alt_37126_size_37144, glam_args)
            _upd_est_37147 = glam_release!(_upd_est_37147, glam_args)
            if _upd_use_dense_37142[]
                _upd_alt_37126 = glam_release!(_upd_alt_37126, glam_args)
                _upd_alt_37126 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_36892, 0), finch_size(_H_slice_36892, 1), ))
                __upd_alt_37126_nnz_count_37130 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_37126_nnz_count_37130_local_46255 = Finch.Scalar{0, Int64}(0)
                (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_37126_nnz_count_37130, ) = kernel_50c2b56a32604b9489f24a6b1056f8c4(_H_slice_36892, G, W, _W_alt_37110, _W_in_dense_37113, H, bc_update, d, nS0, paths, upd, _upd_alt_37126, __upd_alt_37126_nnz_count_37130, ___upd_alt_37126_nnz_count_37130_local_46255, finch_size(_H_slice_36892, 0), finch_size(_H_slice_36892, 1), finch_size(G, 1))
                ___upd_alt_37126_nnz_count_37130_local_46255 = glam_release!(___upd_alt_37126_nnz_count_37130_local_46255, glam_args)
                _H_slice_36892 = glam_release!(_H_slice_36892, glam_args)
                _upd_use_dense_37142 = glam_release!(_upd_use_dense_37142, glam_args)
                __upd_alt_37126_stored_37148 = glam_nnz(_upd_alt_37126, __upd_alt_37126_nnz_count_37130, 0)
                __upd_alt_37126_stored_37149 = glam_nnz(_upd_alt_37126, __upd_alt_37126_nnz_count_37130, 1)
                __upd_alt_37126_nnz_count_37130 = glam_release!(__upd_alt_37126_nnz_count_37130, glam_args)
                __upd_alt_37126_size_37150 = glam_size(_upd_alt_37126, 0)
                __upd_alt_37126_size_37151 = glam_size(_upd_alt_37126, 1)
                _upd_use_dense_37142 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_37152 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_to_sparse_37152, _upd_use_dense_37142, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_344bd28822df46a5af5f6e5e94f5c5bb(__upd_alt_37126_stored_37148, __upd_alt_37126_stored_37149, __upd_alt_37126_size_37150, __upd_alt_37126_size_37151, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_37142, _upd_to_sparse_37152)
                __upd_alt_37126_size_37150 = glam_release!(__upd_alt_37126_size_37150, glam_args)
                __upd_alt_37126_size_37151 = glam_release!(__upd_alt_37126_size_37151, glam_args)
                __upd_alt_37126_stored_37148 = glam_release!(__upd_alt_37126_stored_37148, glam_args)
                __upd_alt_37126_stored_37149 = glam_release!(__upd_alt_37126_stored_37149, glam_args)
                if _upd_to_sparse_37152[]
                    _upd_to_sparse_37152 = glam_release!(_upd_to_sparse_37152, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_37126, 0), finch_size(_upd_alt_37126, 1), ))
                    (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_use_dense_37142, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7e3b898c31b04dfeb0bb7a1cf8f220ee(_upd_alt_37126, _W_alt_37110, _W_in_dense_37113, _upd_use_dense_37142, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_37126, 0), finch_size(_upd_alt_37126, 1))
                else
                    _upd_to_sparse_37152 = glam_release!(_upd_to_sparse_37152, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_36892, 0), finch_size(_H_slice_36892, 1), ))
                (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_use_dense_37142, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_42a1c9f06e154e87a72498c0a0cc8c9b(_H_slice_36892, G, W, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_use_dense_37142, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_36892, 0), finch_size(_H_slice_36892, 1), finch_size(G, 1))
                _H_slice_36892 = glam_release!(_H_slice_36892, glam_args)
            end
            _upd_in_dense_37129 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_in_dense_37129, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_358b3f19f0564710a34bf0cb45407920(_upd_use_dense_37142, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_37129)
            _upd_use_dense_37142 = glam_release!(_upd_use_dense_37142, glam_args)
        end
        if _upd_in_dense_37129[]
            (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_in_dense_37129, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_94019384736e4a0aaafafbe0ea32b772(bc_update, _upd_alt_37126, paths, _W_alt_37110, _W_in_dense_37113, _upd_in_dense_37129, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_in_dense_37129, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e7d064b27715447d8e41ee7ff337d4bc(bc_update, upd, paths, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_in_dense_37129, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_36900 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_36903 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_37110, _W_in_dense_37113, _condition_36903, _upd_alt_37126, _upd_in_dense_37129, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f7629f707f304b94b2e478ec06961e2d(d, _W_alt_37110, _W_in_dense_37113, _upd_alt_37126, _upd_in_dense_37129, G, H, W, bc_update, nS0, paths, upd, _d_36900, _condition_36903)
    end
    _condition_36903 = glam_release!(_condition_36903, glam_args)
    _W_alt_37110 = glam_release!(_W_alt_37110, glam_args)
    _upd_alt_37126 = glam_release!(_upd_alt_37126, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_37113[]
        _W_in_dense_37113 = glam_release!(_W_in_dense_37113, glam_args)
    else
        _W_in_dense_37113 = glam_release!(_W_in_dense_37113, glam_args)
    end
    if _upd_in_dense_37129[]
        _upd_in_dense_37129 = glam_release!(_upd_in_dense_37129, glam_args)
    else
        _upd_in_dense_37129 = glam_release!(_upd_in_dense_37129, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_36898 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_46589 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_15ff6994c1754e649fb1f66cc414dd1b(bc_update, nS0, centrality, _centrality_36898, _nS0_local_46589, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_46589 = glam_release!(_nS0_local_46589, glam_args)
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
