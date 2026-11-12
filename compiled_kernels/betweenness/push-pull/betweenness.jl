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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#27272 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#27272_local#27535 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#27272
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
    Finch.@finch_kernel function kernel_095eceeeabe04684a4e1b937c104cfa5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27255 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, #G_T#27239, #G_stored#27244, #frontier#27228, #frontier_alt#27252, #frontier_in_dense#27255, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d4865ffd241f4a84989b8b0183127f8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 2
# arguments: ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27255 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, #G_T#27239, #G_stored#27244, #frontier#27228, #frontier_alt#27252, #frontier_in_dense#27255, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c056eb71c6d8483096e30cf2f5b6b474(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 3
# arguments: ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27255 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #frontier#27228, #frontier_alt#27252, #frontier_in_dense#27255, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8f161a43758a4b57989e279c02178017(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27255 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_in_dense#27255, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e732d2d92983426da2bc6a19db8e5513(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#27235 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#27235_local#27893 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_be09998bf34a45e4b76b604d99a95e22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#27276 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27277 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27274 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27275 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#27278 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f6d403cccaf149c5b3c71c8550a40bc0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#27272 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#28154 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#28154_local#28240 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#27272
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
    Finch.@finch_kernel function kernel_201c0d8f75b8426e9bfaa4fb2ee0a8e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#27279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27281 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27282 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#27283 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_to_sparse#27283, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3e3ae3f3614c43089104f21ef5b2ae2a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_89cb057f67ac4c25ac21c22c7056d6bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ecca45dba524419a8e15214b681b5848(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#27268_stored#27286 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27268_stored#27287 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27284 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27285 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#27288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f6d403cccaf149c5b3c71c8550a40bc0

# block kernel 12
# arguments: #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#27272 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#27272_local#28664 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#27272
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
    Finch.@finch_kernel function kernel_818b6209d702489ea2bd2fe5e02b77bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#27289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27290 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27291 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27292 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#27293 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_to_sparse#27293, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3e3ae3f3614c43089104f21ef5b2ae2a

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_89cb057f67ac4c25ac21c22c7056d6bc

# block kernel 15
# arguments: #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0ee6fc7cb3474dc1b6682d844d91fc23(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#27273 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, #unvisited_use_dense#27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8659f3e163cc4088be060aedd7327470(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 17
# arguments: #frontier_stored#27240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27242 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27243 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27245 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_size#27246 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27248 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#27249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27250 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27251 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #push_pull_condition#27251, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5ddf7d586d4149e1ae40633fc355b24f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 18
# arguments: ##frontier_alt#27252_size#27324 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27325 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_size#27326 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#27327 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27329 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27322 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27323 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_est#27330 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27321 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27321, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_243c1ebee941403f85cf246d948e3602(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 19
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#27228_alt#27316_nnz_count#27320 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#27228_alt#27316_nnz_count#27320_local#29200 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#27228_alt#27316_nnz_count#27320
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
    Finch.@finch_kernel function kernel_9e9d3bd777434f25a58be522c2255328(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#27228_alt#27316_stored#27331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_stored#27332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27333 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27334 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27321 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_to_sparse#27335 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_to_sparse#27335, ##frontier#27228_use_dense#27321, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2db3da4ccfe849aa904e34db8f4af380(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

# block kernel 21
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27321 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27321, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_e1159fd8cfc84dc1a07e36b225faeb2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27321 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27321, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3f82e0ef3c684814b1c20d28bf5aee2d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#27228_use_dense#27321 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f481f5bc49e64009aa99cc00872881cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 24
# arguments: ##frontier_alt#27252_size#27339 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_size#27341 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27342 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_size#27343 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27337 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27338 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_est#27345 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27336 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27336, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_49db336a139f43289f9f2123502d96c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 25
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#27228_alt#27316_nnz_count#27320 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#29641 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#27228_alt#27316_nnz_count#27320_local#29728 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#27228_alt#27316_nnz_count#27320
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
    Finch.@finch_kernel function kernel_3e5a69fe20854173bc82b60e08f5fda5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#27228_alt#27316_stored#27346 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_stored#27347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27348 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27349 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27336 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_to_sparse#27350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_to_sparse#27350, ##frontier#27228_use_dense#27336, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2db3da4ccfe849aa904e34db8f4af380

# block kernel 27
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27336 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27336, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1159fd8cfc84dc1a07e36b225faeb2e

# block kernel 28
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27336 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#29731 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27336, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_afd480d6cca44380876a6365ca932eb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#27228_use_dense#27336 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f481f5bc49e64009aa99cc00872881cb

# block kernel 30
# arguments: #frontier_stored#27240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27242 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27243 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27245 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_size#27246 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27248 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#27249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27250 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27251 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #push_pull_condition#27251, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5ddf7d586d4149e1ae40633fc355b24f

# block kernel 31
# arguments: ##frontier_alt#27252_size#27354 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#27268_size#27355 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27252_size#27356 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#27357 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27268_stored#27359 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27352 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27353 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_est#27360 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27351, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_45e0a7c75ccb46a88456e1895a570be6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 32
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#27228_alt#27316_nnz_count#27320 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#27228_alt#27316_nnz_count#27320_local#30357 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#27228_alt#27316_nnz_count#27320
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
    Finch.@finch_kernel function kernel_98285db0450548e197532f9b15e2eb53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#27228_alt#27316_stored#27361 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_stored#27362 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27363 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27364 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27351 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_to_sparse#27365 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_to_sparse#27365, ##frontier#27228_use_dense#27351, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2db3da4ccfe849aa904e34db8f4af380

# block kernel 34
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27351 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27351, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1159fd8cfc84dc1a07e36b225faeb2e

# block kernel 35
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27351 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27351, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d6fc8762268c4d8ca5a041090d5d25fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#27228_use_dense#27351 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f481f5bc49e64009aa99cc00872881cb

# block kernel 37
# arguments: ##frontier_alt#27252_size#27369 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#27268_size#27370 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_size#27371 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#27268_stored#27372 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_size#27373 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27367 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27368 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_est#27375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27366, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cf3f185dfef74edca3ce83dc1405ac9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 38
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#27228_alt#27316_nnz_count#27320 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#30798 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#27228_alt#27316_nnz_count#27320_local#30885 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#27228_alt#27316_nnz_count#27320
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
    Finch.@finch_kernel function kernel_5fa9c4b8eda84c75904f171e4a4b5b93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#27228_alt#27316_stored#27376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_stored#27377 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27378 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27379 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27366 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_to_sparse#27380 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_to_sparse#27380, ##frontier#27228_use_dense#27366, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2db3da4ccfe849aa904e34db8f4af380

# block kernel 40
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27366 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27366, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1159fd8cfc84dc1a07e36b225faeb2e

# block kernel 41
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27366 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#30888 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27366, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_945a5606a4a047bbbeca3a0419a8a7aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#27228_use_dense#27366 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f481f5bc49e64009aa99cc00872881cb

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#27235 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#27235_local#27981 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2b685c2a14884a6b935523609d355f9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#27297 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27298 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27295 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27296 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#27299 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f6d403cccaf149c5b3c71c8550a40bc0

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#27272 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#31402 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#31402_local#31488 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#27272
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
    Finch.@finch_kernel function kernel_a7924d0d83c54f1089bdb1fa77318bfd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#27300 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27302 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27303 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#27304 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_to_sparse#27304, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3e3ae3f3614c43089104f21ef5b2ae2a

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_89cb057f67ac4c25ac21c22c7056d6bc

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_9e82cb1453e143cba4ab2ba243c04bf6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#27268_stored#27307 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27268_stored#27308 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27305 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27306 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#27309 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f6d403cccaf149c5b3c71c8550a40bc0

# block kernel 50
# arguments: #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#27272 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#27272_local#31912 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#27272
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
    Finch.@finch_kernel function kernel_45044f4d3bfa4aa58fbc64db837f9766(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#27310 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27311 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#27312 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#27313 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#27314 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_to_sparse#27314, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_3e3ae3f3614c43089104f21ef5b2ae2a

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_89cb057f67ac4c25ac21c22c7056d6bc

# block kernel 53
# arguments: #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_5a8f0aa66f054b8eacbdefc13f00a14a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21,v1,v22,v23,v24,v25
    end
end)

# block kernel 54
# arguments: #unvisited_use_dense#27294 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, #unvisited_use_dense#27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8659f3e163cc4088be060aedd7327470

# block kernel 55
# arguments: #frontier_stored#27240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27242 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27243 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27245 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_size#27246 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27248 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#27249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27250 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27251 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #push_pull_condition#27251, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5ddf7d586d4149e1ae40633fc355b24f

# block kernel 56
# arguments: #frontier_stored#27384 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27385 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27387 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27389 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27382 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27383 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_est#27390 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27381 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27381, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0f1e577aa8a748d196ecfa25836fbf4f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#27228_alt#27316_nnz_count#27320 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#27228_alt#27316_nnz_count#27320_local#32448 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#27228_alt#27316_nnz_count#27320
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
    Finch.@finch_kernel function kernel_92e7c59d44d4410f8deafb2d52c6125e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#27228_alt#27316_stored#27391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_stored#27392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27393 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27394 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27381 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_to_sparse#27395 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_to_sparse#27395, ##frontier#27228_use_dense#27381, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2db3da4ccfe849aa904e34db8f4af380

# block kernel 59
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27381 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27381, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1159fd8cfc84dc1a07e36b225faeb2e

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27381 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27381, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_108d0aa85e194c0fa64b617dcc93b0eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#27228_use_dense#27381 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f481f5bc49e64009aa99cc00872881cb

# block kernel 62
# arguments: #frontier_stored#27399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_size#27401 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27403 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27405 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27397 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27398 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_est#27406 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27396 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27396, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8073b31d6a444a7b9dd2a5dab064c291(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#27228_alt#27316_nnz_count#27320 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#32891 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#27228_alt#27316_nnz_count#27320_local#32978 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#27228_alt#27316_nnz_count#27320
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
    Finch.@finch_kernel function kernel_36a440b1aee74a7ab75c1de5df0db1dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#27228_alt#27316_stored#27407 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_stored#27408 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27409 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27410 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_to_sparse#27411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_to_sparse#27411, ##frontier#27228_use_dense#27396, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2db3da4ccfe849aa904e34db8f4af380

# block kernel 65
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27396, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1159fd8cfc84dc1a07e36b225faeb2e

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#32981 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27396, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_262b520ffc1444f6824a206da54106b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#27228_use_dense#27396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f481f5bc49e64009aa99cc00872881cb

# block kernel 68
# arguments: #frontier_stored#27240 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27241 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27242 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27243 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27245 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_size#27246 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27248 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#27249 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#27250 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#27251 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #push_pull_condition#27251, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_5ddf7d586d4149e1ae40633fc355b24f

# block kernel 69
# arguments: #frontier_stored#27415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27268_size#27416 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#27417 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27418 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27268_stored#27420 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27413 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27414 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_est#27421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27412 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27412, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cddb87f23acf4040ae105ce528473328(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#27228_alt#27316_nnz_count#27320 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#27228_alt#27316_nnz_count#27320_local#33607 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#27228_alt#27316_nnz_count#27320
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
    Finch.@finch_kernel function kernel_08fb67dce9784232aed198c17b4a6d9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#27228_alt#27316_stored#27422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_stored#27423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27424 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27425 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27412 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_to_sparse#27426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_to_sparse#27426, ##frontier#27228_use_dense#27412, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2db3da4ccfe849aa904e34db8f4af380

# block kernel 72
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27412 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27412, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1159fd8cfc84dc1a07e36b225faeb2e

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27412 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27412, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_33d435efc64c4983b0f3e77c7b403bc6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#27228_use_dense#27412 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f481f5bc49e64009aa99cc00872881cb

# block kernel 75
# arguments: #frontier_stored#27430 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#27268_size#27431 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_size#27432 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#27268_stored#27433 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27436 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27428 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27429 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_est#27437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27427 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27427, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_79b6d2b8cd3c44b39c93ccd3ca90b2af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#27228_alt#27316_nnz_count#27320 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#34050 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#27228_alt#27316_nnz_count#27320_local#34137 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#27228_alt#27316_nnz_count#27320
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
    Finch.@finch_kernel function kernel_4e10fd7845fc4639b1c1ae9e487bdb22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#27228_alt#27316_stored#27438 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_stored#27439 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#27228_alt#27316_size#27440 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#27228_alt#27316_size#27441 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_to_sparse#27442 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_to_sparse#27442, ##frontier#27228_use_dense#27427, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2db3da4ccfe849aa904e34db8f4af380

# block kernel 78
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_use_dense#27427 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27427, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1159fd8cfc84dc1a07e36b225faeb2e

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_use_dense#27427 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#34140 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_use_dense#27427, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2889cd94d2bd41979a36bf9d0946f86d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#27228_use_dense#27427 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f481f5bc49e64009aa99cc00872881cb

# block kernel 81
# arguments: ##frontier#27228_stored#27260 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_stored#27261 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_size#27258 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27252_size#27259 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#27262 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_32970d56aef74adcabb9b0948542acd0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 82
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#27252_nnz_count#27256 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#27252_nnz_count#27256_local#34747 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#27252_nnz_count#27256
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
    Finch.@finch_kernel function kernel_39444c1fe9984c0b97600287a454290a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#27252_stored#27263 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_stored#27264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_size#27265 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27252_size#27266 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#27267 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_to_sparse#27267, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4ca3d197a97146b188e1e4b75803501d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 84
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_15b5a99b66ad48f895c5d5d7592bc0dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_15b5a99b66ad48f895c5d5d7592bc0dc

# block kernel 86
# arguments: ##frontier#27228_stored#27260 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_stored#27261 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_size#27258 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27252_size#27259 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#27262 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_32970d56aef74adcabb9b0948542acd0

# block kernel 87
# arguments: #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#27252_nnz_count#27256 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#27252_nnz_count#27256_local#35191 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#27252_nnz_count#27256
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
    Finch.@finch_kernel function kernel_d7e7a1e3cf384528ba20574f2de9ece4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#27252_stored#27263 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_stored#27264 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#27252_size#27265 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#27252_size#27266 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#27267 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_to_sparse#27267, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_4ca3d197a97146b188e1e4b75803501d

# block kernel 89
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_6d225f0c2a254e0991b4faaeba687c43(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1a01f558144747c48a5eabcf1918fd8c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier_use_dense#27257 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27255 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_in_dense#27255, #frontier_use_dense#27257, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_700dee1cd57a4183879684a0ee9c307f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 92
# arguments: #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27255 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35544 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_in_dense#27255, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_677b24a465f443d6a822850fdacae7bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#27239_stored#27247 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27344 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#27239_stored#27435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#27228_alt#27316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#27239 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#27244 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27328 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27358 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#27228 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#27252 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#27255 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#27268 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35634 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#27239_stored#27247, ##G_T#27239_stored#27344, ##G_T#27239_stored#27374, ##G_T#27239_stored#27404, ##G_T#27239_stored#27435, ##frontier#27228_alt#27316, ##frontier#27228_in_dense#27319, #G_T#27239, #G_stored#27244, #G_stored#27328, #G_stored#27358, #G_stored#27388, #G_stored#27419, #frontier#27228, #frontier_alt#27252, #frontier_in_dense#27255, #unvisited_alt#27268, #unvisited_in_dense#27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f30e91aee5394b04b7451318afa86aa1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: #unvisited_in_dense#27271 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#27228_in_dense#27319 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#27315 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#27228_in_dense#27319, #unvisited_in_alt#27315, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_322095dc3b2a41998a010485b94a3441(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#27236 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#27236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f9f0ce790d52476697eae948336a76f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#27236 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27443, #W_in_dense#27446, #condition#27236, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ac2d80a592f142fb9ce9f663d4bb6e3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 97
# arguments: #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#27236 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27443, #W_in_dense#27446, #condition#27236, #upd_alt#27459, #upd_in_dense#27462, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_ffa0f144022040e3a57baf0bf4e4a85e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#27222 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#27223 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27224 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#27237 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#27237_local#35834 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#27223, #H_size#27224, #H_slice#27222, #W_alt#27443, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_149c67ddd18d4f349f2eaa458df0f81f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#27222_stored#27451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#27222_stored#27452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27443_size#27449 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#27443_size#27450 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27223 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27224 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#27222 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#27453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#27448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#27223, #H_size#27224, #H_slice#27222, #W_alt#27443, #W_use_dense#27448, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_34179f9369ac444e9b41030fce4972b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: #H_slice#27222 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#27223 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27224 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#27443_nnz_count#27447 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#27443_nnz_count#27447_local#35943 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#27223, #H_size#27224, #W_alt#27443, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#27443_nnz_count#27447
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
    Finch.@finch_kernel function kernel_059267c02e664190a85c242c9b9e0c10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#27443_stored#27454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27443_stored#27455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27443_size#27456 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#27443_size#27457 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27223 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27224 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#27448 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#27458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#27223, #H_size#27224, #W_alt#27443, #W_to_sparse#27458, #W_use_dense#27448, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_5350493056e6403a99c0d51ed2af39ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 102
# arguments: #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#27223 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27224 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#27448 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#27223, #H_size#27224, #W_alt#27443, #W_use_dense#27448, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c63559bce1d24ddf9c79f3b188983a79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#27222 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#27223 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27224 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#27448 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#27223, #H_size#27224, #W_alt#27443, #W_use_dense#27448, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3a5fc283eeaf4786a6265dee5555020b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#27448 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#27223 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#27224 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#27223, #H_size#27224, #W_alt#27443, #W_in_dense#27446, #W_use_dense#27448, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c4fcf1b797f2484b8973ffe3fc07eb46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#27225 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#27448 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#27238 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#27238_local#36187 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#27225, #W_alt#27443, #W_in_dense#27446, #W_use_dense#27448, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_5f1edf7ec0894ccbb8a19baf05b54743(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#27225_stored#27467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#27225_stored#27468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27459_size#27465 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27459_size#27466 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#27225 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#27469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#27464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#27225, #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_use_dense#27464, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_12b6902d424c48bdaa127c6930451af1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 107
# arguments: #H_slice#27225 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#27459_nnz_count#27463 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#27459_nnz_count#27463_local#36295 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#27459_nnz_count#27463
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
    Finch.@finch_kernel function kernel_c3beeca3c73a4cc0b6ff8d05a54907c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#27459_stored#27470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27459_stored#27471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27459_size#27472 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27459_size#27473 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27464 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#27474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_to_sparse#27474, #upd_use_dense#27464, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_73e2d598754f4428aa2c08d5b816dc1f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 109
# arguments: #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#27464 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_use_dense#27464, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_3827a358496d4b8c9e87cab80fe3beb5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#27225 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27464 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_use_dense#27464, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_cd1059ea689a4c22805dad92897dee80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#27464 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_in_dense#27462, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e7a2ab18436445beae53a372114a9390(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 112
# arguments: ##H_slice#27225_stored#27478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#27225_stored#27479 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27459_size#27476 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27459_size#27477 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#27225 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#27480 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#27475 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#27225, #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_use_dense#27475, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_12b6902d424c48bdaa127c6930451af1

# block kernel 113
# arguments: #H_slice#27225 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#27459_nnz_count#27463 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#27459_nnz_count#27463_local#36588 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#27459_nnz_count#27463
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
    Finch.@finch_kernel function kernel_d0c44f02e08c4709b05314ecd24585e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#27459_stored#27481 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27459_stored#27482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27459_size#27483 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27459_size#27484 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27475 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#27485 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_to_sparse#27485, #upd_use_dense#27475, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_73e2d598754f4428aa2c08d5b816dc1f

# block kernel 115
# arguments: #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#27475 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_use_dense#27475, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_3827a358496d4b8c9e87cab80fe3beb5

# block kernel 116
# arguments: #H_slice#27225 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27475 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_use_dense#27475, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_e91eab5159624499a9524507e4d88de0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#27475 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_in_dense#27462, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_e7a2ab18436445beae53a372114a9390

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#27462 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_in_dense#27462, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1139d01bfd6f4469b6322d8fd73c162b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27462 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#27443, #W_in_dense#27446, #upd_alt#27459, #upd_in_dense#27462, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_6e16dfa9715c42a992fa257a7091705b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27443 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27446 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27459 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27462 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#27233 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#27236 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27443, #W_in_dense#27446, #condition#27236, #upd_alt#27459, #upd_in_dense#27462, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_75e01f9046174109b97a74ef1e46a198(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#27231 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#36922 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_013bf9f15d9e4db499ccbfb560754d5a(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_27272, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_27272_local_27535, _init_arg_27229, _init_arg_27230, _frontier_27228, _G_T_27239, _G_stored_27244, __G_T_27239_stored_27247, _init_arg_27253, _init_arg_27254, _frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, _frontier_in_dense_27255, _init_arg_27269, _init_arg_27270, _unvisited_alt_27268, _unvisited_in_dense_27271, _init_arg_27317, _init_arg_27318, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, __frontier_27228_in_dense_27319, _G_stored_27328, __G_T_27239_stored_27344, _G_stored_27358, __G_T_27239_stored_27374, _G_stored_27388, __G_T_27239_stored_27404, _G_stored_27419, __G_T_27239_stored_27435, _init_arg_27235, __init_arg_27235_local_27893, _unvisited_size_27274, _unvisited_size_27275, _unvisited_stored_27276, _unvisited_stored_27277, _unvisited_est_27278, _unvisited_use_dense_27273, _unvisited_nnz_delta_28154, __unvisited_nnz_delta_28154_local_28240, _unvisited_stored_27279, _unvisited_stored_27280, _unvisited_size_27281, _unvisited_size_27282, _unvisited_to_sparse_27283, _unvisited_size_27284, _unvisited_size_27285, __unvisited_alt_27268_stored_27286, __unvisited_alt_27268_stored_27287, _unvisited_est_27288, __unvisited_nnz_count_27272_local_28664, _unvisited_stored_27289, _unvisited_stored_27290, _unvisited_size_27291, _unvisited_size_27292, _unvisited_to_sparse_27293, _frontier_stored_27240, _unvisited_stored_27241, _frontier_stored_27242, _G_size_27243, _unvisited_stored_27245, __G_T_27239_size_27246, _frontier_size_27248, _push_pull_cost_27249, _push_pull_cost_27250, _push_pull_condition_27251, ___frontier_27228_alt_27316_size_27322, ___frontier_27228_alt_27316_size_27323, __frontier_alt_27252_size_27324, _unvisited_stored_27325, __frontier_alt_27252_size_27326, _G_size_27327, _unvisited_stored_27329, __frontier_27228_est_27330, __frontier_27228_use_dense_27321, ____frontier_27228_alt_27316_nnz_count_27320_local_29200, ___frontier_27228_alt_27316_stored_27331, ___frontier_27228_alt_27316_stored_27332, ___frontier_27228_alt_27316_size_27333, ___frontier_27228_alt_27316_size_27334, __frontier_27228_to_sparse_27335, ___frontier_27228_alt_27316_size_27337, ___frontier_27228_alt_27316_size_27338, __frontier_alt_27252_size_27339, _unvisited_stored_27340, __G_T_27239_size_27341, _unvisited_stored_27342, __frontier_alt_27252_size_27343, __frontier_27228_est_27345, __frontier_27228_use_dense_27336, _short_circuit_29641, ____frontier_27228_alt_27316_nnz_count_27320_local_29728, ___frontier_27228_alt_27316_stored_27346, ___frontier_27228_alt_27316_stored_27347, ___frontier_27228_alt_27316_size_27348, ___frontier_27228_alt_27316_size_27349, __frontier_27228_to_sparse_27350, _short_circuit_29731, ___frontier_27228_alt_27316_size_27352, ___frontier_27228_alt_27316_size_27353, __frontier_alt_27252_size_27354, __unvisited_alt_27268_size_27355, __frontier_alt_27252_size_27356, _G_size_27357, __unvisited_alt_27268_stored_27359, __frontier_27228_est_27360, __frontier_27228_use_dense_27351, ____frontier_27228_alt_27316_nnz_count_27320_local_30357, ___frontier_27228_alt_27316_stored_27361, ___frontier_27228_alt_27316_stored_27362, ___frontier_27228_alt_27316_size_27363, ___frontier_27228_alt_27316_size_27364, __frontier_27228_to_sparse_27365, ___frontier_27228_alt_27316_size_27367, ___frontier_27228_alt_27316_size_27368, __frontier_alt_27252_size_27369, __unvisited_alt_27268_size_27370, __G_T_27239_size_27371, __unvisited_alt_27268_stored_27372, __frontier_alt_27252_size_27373, __frontier_27228_est_27375, __frontier_27228_use_dense_27366, _short_circuit_30798, ____frontier_27228_alt_27316_nnz_count_27320_local_30885, ___frontier_27228_alt_27316_stored_27376, ___frontier_27228_alt_27316_stored_27377, ___frontier_27228_alt_27316_size_27378, ___frontier_27228_alt_27316_size_27379, __frontier_27228_to_sparse_27380, _short_circuit_30888, __init_arg_27235_local_27981, _unvisited_size_27295, _unvisited_size_27296, _unvisited_stored_27297, _unvisited_stored_27298, _unvisited_est_27299, _unvisited_use_dense_27294, _unvisited_nnz_delta_31402, __unvisited_nnz_delta_31402_local_31488, _unvisited_stored_27300, _unvisited_stored_27301, _unvisited_size_27302, _unvisited_size_27303, _unvisited_to_sparse_27304, _unvisited_size_27305, _unvisited_size_27306, __unvisited_alt_27268_stored_27307, __unvisited_alt_27268_stored_27308, _unvisited_est_27309, __unvisited_nnz_count_27272_local_31912, _unvisited_stored_27310, _unvisited_stored_27311, _unvisited_size_27312, _unvisited_size_27313, _unvisited_to_sparse_27314, ___frontier_27228_alt_27316_size_27382, ___frontier_27228_alt_27316_size_27383, _frontier_stored_27384, _unvisited_stored_27385, _frontier_stored_27386, _G_size_27387, _unvisited_stored_27389, __frontier_27228_est_27390, __frontier_27228_use_dense_27381, ____frontier_27228_alt_27316_nnz_count_27320_local_32448, ___frontier_27228_alt_27316_stored_27391, ___frontier_27228_alt_27316_stored_27392, ___frontier_27228_alt_27316_size_27393, ___frontier_27228_alt_27316_size_27394, __frontier_27228_to_sparse_27395, ___frontier_27228_alt_27316_size_27397, ___frontier_27228_alt_27316_size_27398, _frontier_stored_27399, _unvisited_stored_27400, __G_T_27239_size_27401, _unvisited_stored_27402, _frontier_stored_27403, _frontier_size_27405, __frontier_27228_est_27406, __frontier_27228_use_dense_27396, _short_circuit_32891, ____frontier_27228_alt_27316_nnz_count_27320_local_32978, ___frontier_27228_alt_27316_stored_27407, ___frontier_27228_alt_27316_stored_27408, ___frontier_27228_alt_27316_size_27409, ___frontier_27228_alt_27316_size_27410, __frontier_27228_to_sparse_27411, _short_circuit_32981, ___frontier_27228_alt_27316_size_27413, ___frontier_27228_alt_27316_size_27414, _frontier_stored_27415, __unvisited_alt_27268_size_27416, _frontier_stored_27417, _G_size_27418, __unvisited_alt_27268_stored_27420, __frontier_27228_est_27421, __frontier_27228_use_dense_27412, ____frontier_27228_alt_27316_nnz_count_27320_local_33607, ___frontier_27228_alt_27316_stored_27422, ___frontier_27228_alt_27316_stored_27423, ___frontier_27228_alt_27316_size_27424, ___frontier_27228_alt_27316_size_27425, __frontier_27228_to_sparse_27426, ___frontier_27228_alt_27316_size_27428, ___frontier_27228_alt_27316_size_27429, _frontier_stored_27430, __unvisited_alt_27268_size_27431, __G_T_27239_size_27432, __unvisited_alt_27268_stored_27433, _frontier_stored_27434, _frontier_size_27436, __frontier_27228_est_27437, __frontier_27228_use_dense_27427, _short_circuit_34050, ____frontier_27228_alt_27316_nnz_count_27320_local_34137, ___frontier_27228_alt_27316_stored_27438, ___frontier_27228_alt_27316_stored_27439, ___frontier_27228_alt_27316_size_27440, ___frontier_27228_alt_27316_size_27441, __frontier_27228_to_sparse_27442, _short_circuit_34140, __frontier_alt_27252_size_27258, __frontier_alt_27252_size_27259, __frontier_27228_stored_27260, __frontier_27228_stored_27261, _frontier_est_27262, _frontier_use_dense_27257, ___frontier_alt_27252_nnz_count_27256_local_34747, __frontier_alt_27252_stored_27263, __frontier_alt_27252_stored_27264, __frontier_alt_27252_size_27265, __frontier_alt_27252_size_27266, _frontier_to_sparse_27267, ___frontier_alt_27252_nnz_count_27256_local_35191, _nonempty_local_35544, _nonempty_local_35634, _unvisited_in_alt_27315, _condition_27236, _init_arg_27444, _init_arg_27445, _W_alt_27443, __W_alt_27443_nnz_count_27447, _W_in_dense_27446, _init_arg_27460, _init_arg_27461, _upd_alt_27459, __upd_alt_27459_nnz_count_27463, _upd_in_dense_27462, _H_size_27223, _H_size_27224, _H_slice_27222, _init_arg_27237, __init_arg_27237_local_35834, __W_alt_27443_size_27449, __W_alt_27443_size_27450, __H_slice_27222_stored_27451, __H_slice_27222_stored_27452, _W_est_27453, _W_use_dense_27448, ___W_alt_27443_nnz_count_27447_local_35943, __W_alt_27443_stored_27454, __W_alt_27443_stored_27455, __W_alt_27443_size_27456, __W_alt_27443_size_27457, _W_to_sparse_27458, _H_slice_27225, _init_arg_27238, __init_arg_27238_local_36187, __upd_alt_27459_size_27465, __upd_alt_27459_size_27466, __H_slice_27225_stored_27467, __H_slice_27225_stored_27468, _upd_est_27469, _upd_use_dense_27464, ___upd_alt_27459_nnz_count_27463_local_36295, __upd_alt_27459_stored_27470, __upd_alt_27459_stored_27471, __upd_alt_27459_size_27472, __upd_alt_27459_size_27473, _upd_to_sparse_27474, __upd_alt_27459_size_27476, __upd_alt_27459_size_27477, __H_slice_27225_stored_27478, __H_slice_27225_stored_27479, _upd_est_27480, _upd_use_dense_27475, ___upd_alt_27459_nnz_count_27463_local_36588, __upd_alt_27459_stored_27481, __upd_alt_27459_stored_27482, __upd_alt_27459_size_27483, __upd_alt_27459_size_27484, _upd_to_sparse_27485, _d_27233, centrality, _centrality_27231, _nS0_local_36922
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_27272 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_27272 = glam_release!(_unvisited_nnz_count_27272, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_27272 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_27272_local_27535 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_27272, ) = kernel_095eceeeabe04684a4e1b937c104cfa5(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_27272, __unvisited_nnz_count_27272_local_27535, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_27272_local_27535 = glam_release!(__unvisited_nnz_count_27272_local_27535, glam_args)
    _init_arg_27229 = glam_size(frontier, 0)
    _init_arg_27230 = glam_size(frontier, 1)
    _frontier_27228 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27229[]) * Int(_init_arg_27230[]))), Int(_init_arg_27230[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_27229[]) + 1)), zeros(Bool, Int(_init_arg_27229[]) * Int(_init_arg_27230[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_27229[])))
    _init_arg_27229 = glam_release!(_init_arg_27229, glam_args)
    _init_arg_27230 = glam_release!(_init_arg_27230, glam_args)
    _G_T_27239 = glam_transpose(G, (1, 0,))
    _G_stored_27244 = glam_dimension_size(G, 1)
    __G_T_27239_stored_27247 = glam_dimension_size(_G_T_27239, 1)
    _init_arg_27253 = glam_size(frontier, 0)
    _init_arg_27254 = glam_size(frontier, 1)
    _frontier_alt_27252 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27253[]) * Int(_init_arg_27254[]))), Int(_init_arg_27254[])), Int(_init_arg_27253[])))
    _init_arg_27253 = glam_release!(_init_arg_27253, glam_args)
    _init_arg_27254 = glam_release!(_init_arg_27254, glam_args)
    __frontier_alt_27252_nnz_count_27256 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_27255 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_27239_stored_27247, _G_T_27239, _G_stored_27244, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_d4865ffd241f4a84989b8b0183127f8c(__G_T_27239_stored_27247, _G_T_27239, _G_stored_27244, _frontier_27228, _frontier_alt_27252, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_27255)
    _init_arg_27269 = glam_size(unvisited, 0)
    _init_arg_27270 = glam_size(unvisited, 1)
    _unvisited_alt_27268 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_27269[]) * Int(_init_arg_27270[]))), Int(_init_arg_27270[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_27269[]) + 1)), zeros(Bool, Int(_init_arg_27269[]) * Int(_init_arg_27270[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_27269[])))
    _init_arg_27269 = glam_release!(_init_arg_27269, glam_args)
    _init_arg_27270 = glam_release!(_init_arg_27270, glam_args)
    _unvisited_in_dense_27271 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_27239_stored_27247, _G_T_27239, _G_stored_27244, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_c056eb71c6d8483096e30cf2f5b6b474(__G_T_27239_stored_27247, _G_T_27239, _G_stored_27244, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_27271)
    _init_arg_27317 = glam_size(_frontier_27228, 0)
    _init_arg_27318 = glam_size(_frontier_27228, 1)
    __frontier_27228_alt_27316 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27317[]) * Int(_init_arg_27318[]))), Int(_init_arg_27318[])), Int(_init_arg_27317[])))
    _init_arg_27317 = glam_release!(_init_arg_27317, glam_args)
    _init_arg_27318 = glam_release!(_init_arg_27318, glam_args)
    ___frontier_27228_alt_27316_nnz_count_27320 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_27239_stored_27247, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_8f161a43758a4b57989e279c02178017(__G_T_27239_stored_27247, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_27228_in_dense_27319)
    _G_stored_27328 = glam_dimension_size(G, 1)
    __G_T_27239_stored_27344 = glam_dimension_size(_G_T_27239, 1)
    _G_stored_27358 = glam_dimension_size(G, 1)
    __G_T_27239_stored_27374 = glam_dimension_size(_G_T_27239, 1)
    _G_stored_27388 = glam_dimension_size(G, 1)
    __G_T_27239_stored_27404 = glam_dimension_size(_G_T_27239, 1)
    _G_stored_27419 = glam_dimension_size(G, 1)
    __G_T_27239_stored_27435 = glam_dimension_size(_G_T_27239, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e732d2d92983426da2bc6a19db8e5513(d, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_27228_in_dense_27319 = glam_release!(__frontier_27228_in_dense_27319, glam_args)
        if _frontier_in_dense_27255[]
            _frontier_in_dense_27255 = glam_release!(_frontier_in_dense_27255, glam_args)
            _init_arg_27235 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_27235_local_27893 = Finch.Scalar{0, Int64}(0)
            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_be09998bf34a45e4b76b604d99a95e22(paths, _frontier_alt_27252, d, H, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_alt_27268, _unvisited_in_dense_27271, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_27235, __init_arg_27235_local_27893, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_27235_local_27893 = glam_release!(__init_arg_27235_local_27893, glam_args)
            _init_arg_27235 = glam_release!(_init_arg_27235, glam_args)
            if _unvisited_in_dense_27271[]
                _unvisited_in_dense_27271 = glam_release!(_unvisited_in_dense_27271, glam_args)
                _unvisited_size_27274 = glam_size(unvisited, 0)
                _unvisited_size_27275 = glam_size(unvisited, 1)
                _unvisited_stored_27276 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                _unvisited_stored_27277 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                _unvisited_est_27278 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_27273 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f6d403cccaf149c5b3c71c8550a40bc0(_unvisited_stored_27276, _unvisited_stored_27277, _unvisited_size_27274, _unvisited_size_27275, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_27278, _unvisited_use_dense_27273)
                _unvisited_est_27278 = glam_release!(_unvisited_est_27278, glam_args)
                _unvisited_size_27274 = glam_release!(_unvisited_size_27274, glam_args)
                _unvisited_size_27275 = glam_release!(_unvisited_size_27275, glam_args)
                _unvisited_stored_27276 = glam_release!(_unvisited_stored_27276, glam_args)
                _unvisited_stored_27277 = glam_release!(_unvisited_stored_27277, glam_args)
                if _unvisited_use_dense_27273[]
                    _unvisited_nnz_delta_28154 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_28154_local_28240 = Finch.Scalar{0, Int64}(0)
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_27272, ) = kernel_201c0d8f75b8426e9bfaa4fb2ee0a8e2(unvisited, _frontier_alt_27252, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_27272, _unvisited_nnz_delta_28154, __unvisited_nnz_delta_28154_local_28240, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_28154_local_28240 = glam_release!(__unvisited_nnz_delta_28154_local_28240, glam_args)
                    _unvisited_nnz_delta_28154 = glam_release!(_unvisited_nnz_delta_28154, glam_args)
                    _unvisited_use_dense_27273 = glam_release!(_unvisited_use_dense_27273, glam_args)
                    _unvisited_stored_27279 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                    _unvisited_stored_27280 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                    _unvisited_size_27281 = glam_size(unvisited, 0)
                    _unvisited_size_27282 = glam_size(unvisited, 1)
                    _unvisited_use_dense_27273 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_27283 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_to_sparse_27283, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3e3ae3f3614c43089104f21ef5b2ae2a(_unvisited_stored_27279, _unvisited_stored_27280, _unvisited_size_27281, _unvisited_size_27282, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_27273, _unvisited_to_sparse_27283)
                    _unvisited_size_27281 = glam_release!(_unvisited_size_27281, glam_args)
                    _unvisited_size_27282 = glam_release!(_unvisited_size_27282, glam_args)
                    _unvisited_stored_27279 = glam_release!(_unvisited_stored_27279, glam_args)
                    _unvisited_stored_27280 = glam_release!(_unvisited_stored_27280, glam_args)
                    if _unvisited_to_sparse_27283[]
                        _unvisited_to_sparse_27283 = glam_release!(_unvisited_to_sparse_27283, glam_args)
                        _unvisited_alt_27268 = glam_release!(_unvisited_alt_27268, glam_args)
                        _unvisited_alt_27268 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89cb057f67ac4c25ac21c22c7056d6bc(unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27268, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_27283 = glam_release!(_unvisited_to_sparse_27283, glam_args)
                    end
                else
                    _unvisited_alt_27268 = glam_release!(_unvisited_alt_27268, glam_args)
                    _unvisited_alt_27268 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ecca45dba524419a8e15214b681b5848(unvisited, _frontier_alt_27252, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27268, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_27271 = glam_release!(_unvisited_in_dense_27271, glam_args)
                _unvisited_size_27284 = glam_size(unvisited, 0)
                _unvisited_size_27285 = glam_size(unvisited, 1)
                __unvisited_alt_27268_stored_27286 = glam_dimension_size(_unvisited_alt_27268, 0)
                __unvisited_alt_27268_stored_27287 = glam_dimension_size(_unvisited_alt_27268, 1)
                _unvisited_est_27288 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_27273 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f6d403cccaf149c5b3c71c8550a40bc0(__unvisited_alt_27268_stored_27286, __unvisited_alt_27268_stored_27287, _unvisited_size_27284, _unvisited_size_27285, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_27288, _unvisited_use_dense_27273)
                __unvisited_alt_27268_stored_27286 = glam_release!(__unvisited_alt_27268_stored_27286, glam_args)
                __unvisited_alt_27268_stored_27287 = glam_release!(__unvisited_alt_27268_stored_27287, glam_args)
                _unvisited_est_27288 = glam_release!(_unvisited_est_27288, glam_args)
                _unvisited_size_27284 = glam_release!(_unvisited_size_27284, glam_args)
                _unvisited_size_27285 = glam_release!(_unvisited_size_27285, glam_args)
                if _unvisited_use_dense_27273[]
                    _unvisited_nnz_count_27272 = glam_release!(_unvisited_nnz_count_27272, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_27268, 0), finch_size(_unvisited_alt_27268, 1), ))
                    _unvisited_nnz_count_27272 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_27272_local_28664 = Finch.Scalar{0, Int64}(0)
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_27272, ) = kernel_818b6209d702489ea2bd2fe5e02b77bd(_unvisited_alt_27268, _frontier_alt_27252, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_27272, __unvisited_nnz_count_27272_local_28664, finch_size(_unvisited_alt_27268, 0), finch_size(_unvisited_alt_27268, 1))
                    __unvisited_nnz_count_27272_local_28664 = glam_release!(__unvisited_nnz_count_27272_local_28664, glam_args)
                    _unvisited_use_dense_27273 = glam_release!(_unvisited_use_dense_27273, glam_args)
                    _unvisited_stored_27289 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                    _unvisited_stored_27290 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                    _unvisited_size_27291 = glam_size(unvisited, 0)
                    _unvisited_size_27292 = glam_size(unvisited, 1)
                    _unvisited_use_dense_27273 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_27293 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_to_sparse_27293, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3e3ae3f3614c43089104f21ef5b2ae2a(_unvisited_stored_27289, _unvisited_stored_27290, _unvisited_size_27291, _unvisited_size_27292, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_27273, _unvisited_to_sparse_27293)
                    _unvisited_size_27291 = glam_release!(_unvisited_size_27291, glam_args)
                    _unvisited_size_27292 = glam_release!(_unvisited_size_27292, glam_args)
                    _unvisited_stored_27289 = glam_release!(_unvisited_stored_27289, glam_args)
                    _unvisited_stored_27290 = glam_release!(_unvisited_stored_27290, glam_args)
                    if _unvisited_to_sparse_27293[]
                        _unvisited_to_sparse_27293 = glam_release!(_unvisited_to_sparse_27293, glam_args)
                        _unvisited_alt_27268 = glam_release!(_unvisited_alt_27268, glam_args)
                        _unvisited_alt_27268 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89cb057f67ac4c25ac21c22c7056d6bc(unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27268, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_27293 = glam_release!(_unvisited_to_sparse_27293, glam_args)
                    end
                else
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0ee6fc7cb3474dc1b6682d844d91fc23(_unvisited_alt_27268, _frontier_alt_27252, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_27268, 0), finch_size(_unvisited_alt_27268, 1))
                end
            end
            _unvisited_in_dense_27271 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, _unvisited_use_dense_27273, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8659f3e163cc4088be060aedd7327470(_unvisited_use_dense_27273, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_27271)
            _frontier_stored_27240 = glam_nnz(_frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, 0)
            if _unvisited_use_dense_27273[]
                _unvisited_use_dense_27273 = glam_release!(_unvisited_use_dense_27273, glam_args)
                _unvisited_stored_27241 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                _frontier_stored_27242 = glam_nnz(_frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, 1)
                _G_size_27243 = glam_size(G, 0)
                _unvisited_stored_27245 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                __G_T_27239_size_27246 = glam_size(_G_T_27239, 0)
                _frontier_size_27248 = glam_size(_frontier_alt_27252, 1)
                _push_pull_cost_27249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_27250 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_27251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _push_pull_condition_27251, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5ddf7d586d4149e1ae40633fc355b24f(_frontier_stored_27240, _unvisited_stored_27241, _frontier_stored_27242, _G_size_27243, _G_stored_27244, _unvisited_stored_27245, __G_T_27239_size_27246, __G_T_27239_stored_27247, _frontier_size_27248, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_27249, _push_pull_cost_27250, _push_pull_condition_27251)
                __G_T_27239_size_27246 = glam_release!(__G_T_27239_size_27246, glam_args)
                _G_size_27243 = glam_release!(_G_size_27243, glam_args)
                _frontier_size_27248 = glam_release!(_frontier_size_27248, glam_args)
                _frontier_stored_27240 = glam_release!(_frontier_stored_27240, glam_args)
                _frontier_stored_27242 = glam_release!(_frontier_stored_27242, glam_args)
                _push_pull_cost_27249 = glam_release!(_push_pull_cost_27249, glam_args)
                _push_pull_cost_27250 = glam_release!(_push_pull_cost_27250, glam_args)
                _unvisited_stored_27241 = glam_release!(_unvisited_stored_27241, glam_args)
                _unvisited_stored_27245 = glam_release!(_unvisited_stored_27245, glam_args)
                if _push_pull_condition_27251[]
                    _push_pull_condition_27251 = glam_release!(_push_pull_condition_27251, glam_args)
                    ___frontier_27228_alt_27316_size_27322 = glam_size(__frontier_27228_alt_27316, 0)
                    ___frontier_27228_alt_27316_size_27323 = glam_size(__frontier_27228_alt_27316, 1)
                    __frontier_alt_27252_size_27324 = glam_size(_frontier_alt_27252, 0)
                    _unvisited_stored_27325 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                    __frontier_alt_27252_size_27326 = glam_size(_frontier_alt_27252, 1)
                    _G_size_27327 = glam_size(G, 0)
                    _unvisited_stored_27329 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                    __frontier_27228_est_27330 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_27228_use_dense_27321 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27321, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_243c1ebee941403f85cf246d948e3602(__frontier_alt_27252_size_27324, _unvisited_stored_27325, __frontier_alt_27252_size_27326, _G_size_27327, _G_stored_27328, _unvisited_stored_27329, ___frontier_27228_alt_27316_size_27322, ___frontier_27228_alt_27316_size_27323, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_est_27330, __frontier_27228_use_dense_27321)
                    ___frontier_27228_alt_27316_size_27322 = glam_release!(___frontier_27228_alt_27316_size_27322, glam_args)
                    ___frontier_27228_alt_27316_size_27323 = glam_release!(___frontier_27228_alt_27316_size_27323, glam_args)
                    __frontier_27228_est_27330 = glam_release!(__frontier_27228_est_27330, glam_args)
                    __frontier_alt_27252_size_27324 = glam_release!(__frontier_alt_27252_size_27324, glam_args)
                    __frontier_alt_27252_size_27326 = glam_release!(__frontier_alt_27252_size_27326, glam_args)
                    _G_size_27327 = glam_release!(_G_size_27327, glam_args)
                    _unvisited_stored_27325 = glam_release!(_unvisited_stored_27325, glam_args)
                    _unvisited_stored_27329 = glam_release!(_unvisited_stored_27329, glam_args)
                    if __frontier_27228_use_dense_27321[]
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
                        __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
                        __frontier_27228_alt_27316 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_27252, 0), finch_size(G, 1), ))
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_27228_alt_27316_nnz_count_27320_local_29200 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_27228_alt_27316_nnz_count_27320, ) = kernel_9e9d3bd777434f25a58be522c2255328(_frontier_alt_27252, G, unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_alt_27268, _unvisited_in_dense_27271, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, ____frontier_27228_alt_27316_nnz_count_27320_local_29200, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), finch_size(G, 1))
                        ____frontier_27228_alt_27316_nnz_count_27320_local_29200 = glam_release!(____frontier_27228_alt_27316_nnz_count_27320_local_29200, glam_args)
                        __frontier_27228_use_dense_27321 = glam_release!(__frontier_27228_use_dense_27321, glam_args)
                        ___frontier_27228_alt_27316_stored_27331 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
                        ___frontier_27228_alt_27316_stored_27332 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
                        ___frontier_27228_alt_27316_size_27333 = glam_size(__frontier_27228_alt_27316, 0)
                        ___frontier_27228_alt_27316_size_27334 = glam_size(__frontier_27228_alt_27316, 1)
                        __frontier_27228_use_dense_27321 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_27228_to_sparse_27335 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_to_sparse_27335, __frontier_27228_use_dense_27321, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2db3da4ccfe849aa904e34db8f4af380(___frontier_27228_alt_27316_stored_27331, ___frontier_27228_alt_27316_stored_27332, ___frontier_27228_alt_27316_size_27333, ___frontier_27228_alt_27316_size_27334, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_use_dense_27321, __frontier_27228_to_sparse_27335)
                        ___frontier_27228_alt_27316_size_27333 = glam_release!(___frontier_27228_alt_27316_size_27333, glam_args)
                        ___frontier_27228_alt_27316_size_27334 = glam_release!(___frontier_27228_alt_27316_size_27334, glam_args)
                        ___frontier_27228_alt_27316_stored_27331 = glam_release!(___frontier_27228_alt_27316_stored_27331, glam_args)
                        ___frontier_27228_alt_27316_stored_27332 = glam_release!(___frontier_27228_alt_27316_stored_27332, glam_args)
                        if __frontier_27228_to_sparse_27335[]
                            __frontier_27228_to_sparse_27335 = glam_release!(__frontier_27228_to_sparse_27335, glam_args)
                            _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                            _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27321, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1159fd8cfc84dc1a07e36b225faeb2e(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_use_dense_27321, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                        else
                            __frontier_27228_to_sparse_27335 = glam_release!(__frontier_27228_to_sparse_27335, glam_args)
                        end
                    else
                        _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                        _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27252, 0), finch_size(G, 1), ))
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27321, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3f82e0ef3c684814b1c20d28bf5aee2d(_frontier_alt_27252, G, unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27321, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _unvisited_alt_27268, _unvisited_in_dense_27271, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_27228, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), finch_size(G, 1))
                    end
                    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f481f5bc49e64009aa99cc00872881cb(__frontier_27228_use_dense_27321, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_in_dense_27319)
                    __frontier_27228_use_dense_27321 = glam_release!(__frontier_27228_use_dense_27321, glam_args)
                else
                    _push_pull_condition_27251 = glam_release!(_push_pull_condition_27251, glam_args)
                    ___frontier_27228_alt_27316_size_27337 = glam_size(__frontier_27228_alt_27316, 0)
                    ___frontier_27228_alt_27316_size_27338 = glam_size(__frontier_27228_alt_27316, 1)
                    __frontier_alt_27252_size_27339 = glam_size(_frontier_alt_27252, 0)
                    _unvisited_stored_27340 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                    __G_T_27239_size_27341 = glam_size(_G_T_27239, 0)
                    _unvisited_stored_27342 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                    __frontier_alt_27252_size_27343 = glam_size(_frontier_alt_27252, 1)
                    __frontier_27228_est_27345 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_27228_use_dense_27336 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27336, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_49db336a139f43289f9f2123502d96c4(__frontier_alt_27252_size_27339, _unvisited_stored_27340, __G_T_27239_size_27341, _unvisited_stored_27342, __frontier_alt_27252_size_27343, __G_T_27239_stored_27344, ___frontier_27228_alt_27316_size_27337, ___frontier_27228_alt_27316_size_27338, __G_T_27239_stored_27247, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_est_27345, __frontier_27228_use_dense_27336)
                    ___frontier_27228_alt_27316_size_27337 = glam_release!(___frontier_27228_alt_27316_size_27337, glam_args)
                    ___frontier_27228_alt_27316_size_27338 = glam_release!(___frontier_27228_alt_27316_size_27338, glam_args)
                    __G_T_27239_size_27341 = glam_release!(__G_T_27239_size_27341, glam_args)
                    __frontier_27228_est_27345 = glam_release!(__frontier_27228_est_27345, glam_args)
                    __frontier_alt_27252_size_27339 = glam_release!(__frontier_alt_27252_size_27339, glam_args)
                    __frontier_alt_27252_size_27343 = glam_release!(__frontier_alt_27252_size_27343, glam_args)
                    _unvisited_stored_27340 = glam_release!(_unvisited_stored_27340, glam_args)
                    _unvisited_stored_27342 = glam_release!(_unvisited_stored_27342, glam_args)
                    if __frontier_27228_use_dense_27336[]
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
                        __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
                        __frontier_27228_alt_27316 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_27252, 0), finch_size(_G_T_27239, 0), ))
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_29641 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_27228_alt_27316_nnz_count_27320_local_29728 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_27228_alt_27316_nnz_count_27320, ) = kernel_3e5a69fe20854173bc82b60e08f5fda5(_frontier_alt_27252, _G_T_27239, unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, _short_circuit_29641, ____frontier_27228_alt_27316_nnz_count_27320_local_29728, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), finch_size(_G_T_27239, 0))
                        ____frontier_27228_alt_27316_nnz_count_27320_local_29728 = glam_release!(____frontier_27228_alt_27316_nnz_count_27320_local_29728, glam_args)
                        __frontier_27228_use_dense_27336 = glam_release!(__frontier_27228_use_dense_27336, glam_args)
                        _short_circuit_29641 = glam_release!(_short_circuit_29641, glam_args)
                        ___frontier_27228_alt_27316_stored_27346 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
                        ___frontier_27228_alt_27316_stored_27347 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
                        ___frontier_27228_alt_27316_size_27348 = glam_size(__frontier_27228_alt_27316, 0)
                        ___frontier_27228_alt_27316_size_27349 = glam_size(__frontier_27228_alt_27316, 1)
                        __frontier_27228_use_dense_27336 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_27228_to_sparse_27350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_to_sparse_27350, __frontier_27228_use_dense_27336, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2db3da4ccfe849aa904e34db8f4af380(___frontier_27228_alt_27316_stored_27346, ___frontier_27228_alt_27316_stored_27347, ___frontier_27228_alt_27316_size_27348, ___frontier_27228_alt_27316_size_27349, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_use_dense_27336, __frontier_27228_to_sparse_27350)
                        ___frontier_27228_alt_27316_size_27348 = glam_release!(___frontier_27228_alt_27316_size_27348, glam_args)
                        ___frontier_27228_alt_27316_size_27349 = glam_release!(___frontier_27228_alt_27316_size_27349, glam_args)
                        ___frontier_27228_alt_27316_stored_27346 = glam_release!(___frontier_27228_alt_27316_stored_27346, glam_args)
                        ___frontier_27228_alt_27316_stored_27347 = glam_release!(___frontier_27228_alt_27316_stored_27347, glam_args)
                        if __frontier_27228_to_sparse_27350[]
                            __frontier_27228_to_sparse_27350 = glam_release!(__frontier_27228_to_sparse_27350, glam_args)
                            _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                            _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27336, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1159fd8cfc84dc1a07e36b225faeb2e(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_use_dense_27336, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                        else
                            __frontier_27228_to_sparse_27350 = glam_release!(__frontier_27228_to_sparse_27350, glam_args)
                        end
                    else
                        _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                        _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27252, 0), finch_size(_G_T_27239, 0), ))
                        _short_circuit_29731 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27336, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_afd480d6cca44380876a6365ca932eb0(_frontier_alt_27252, _G_T_27239, unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27336, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_27228, _short_circuit_29731, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), finch_size(_G_T_27239, 0))
                        _short_circuit_29731 = glam_release!(_short_circuit_29731, glam_args)
                    end
                    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f481f5bc49e64009aa99cc00872881cb(__frontier_27228_use_dense_27336, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_in_dense_27319)
                    __frontier_27228_use_dense_27336 = glam_release!(__frontier_27228_use_dense_27336, glam_args)
                end
            else
                _unvisited_use_dense_27273 = glam_release!(_unvisited_use_dense_27273, glam_args)
                _unvisited_stored_27241 = glam_dimension_size(_unvisited_alt_27268, 0)
                _frontier_stored_27242 = glam_nnz(_frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, 1)
                _G_size_27243 = glam_size(G, 0)
                _unvisited_stored_27245 = glam_dimension_size(_unvisited_alt_27268, 1)
                __G_T_27239_size_27246 = glam_size(_G_T_27239, 0)
                _frontier_size_27248 = glam_size(_frontier_alt_27252, 1)
                _push_pull_cost_27249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_27250 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_27251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _push_pull_condition_27251, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5ddf7d586d4149e1ae40633fc355b24f(_frontier_stored_27240, _unvisited_stored_27241, _frontier_stored_27242, _G_size_27243, _G_stored_27244, _unvisited_stored_27245, __G_T_27239_size_27246, __G_T_27239_stored_27247, _frontier_size_27248, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_27249, _push_pull_cost_27250, _push_pull_condition_27251)
                __G_T_27239_size_27246 = glam_release!(__G_T_27239_size_27246, glam_args)
                _G_size_27243 = glam_release!(_G_size_27243, glam_args)
                _frontier_size_27248 = glam_release!(_frontier_size_27248, glam_args)
                _frontier_stored_27240 = glam_release!(_frontier_stored_27240, glam_args)
                _frontier_stored_27242 = glam_release!(_frontier_stored_27242, glam_args)
                _push_pull_cost_27249 = glam_release!(_push_pull_cost_27249, glam_args)
                _push_pull_cost_27250 = glam_release!(_push_pull_cost_27250, glam_args)
                _unvisited_stored_27241 = glam_release!(_unvisited_stored_27241, glam_args)
                _unvisited_stored_27245 = glam_release!(_unvisited_stored_27245, glam_args)
                if _push_pull_condition_27251[]
                    _push_pull_condition_27251 = glam_release!(_push_pull_condition_27251, glam_args)
                    ___frontier_27228_alt_27316_size_27352 = glam_size(__frontier_27228_alt_27316, 0)
                    ___frontier_27228_alt_27316_size_27353 = glam_size(__frontier_27228_alt_27316, 1)
                    __frontier_alt_27252_size_27354 = glam_size(_frontier_alt_27252, 0)
                    __unvisited_alt_27268_size_27355 = glam_size(_unvisited_alt_27268, 0)
                    __frontier_alt_27252_size_27356 = glam_size(_frontier_alt_27252, 1)
                    _G_size_27357 = glam_size(G, 0)
                    __unvisited_alt_27268_stored_27359 = glam_dimension_size(_unvisited_alt_27268, 1)
                    __frontier_27228_est_27360 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_27228_use_dense_27351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27351, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_45e0a7c75ccb46a88456e1895a570be6(__frontier_alt_27252_size_27354, __unvisited_alt_27268_size_27355, __frontier_alt_27252_size_27356, _G_size_27357, _G_stored_27358, __unvisited_alt_27268_stored_27359, ___frontier_27228_alt_27316_size_27352, ___frontier_27228_alt_27316_size_27353, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_est_27360, __frontier_27228_use_dense_27351)
                    ___frontier_27228_alt_27316_size_27352 = glam_release!(___frontier_27228_alt_27316_size_27352, glam_args)
                    ___frontier_27228_alt_27316_size_27353 = glam_release!(___frontier_27228_alt_27316_size_27353, glam_args)
                    __frontier_27228_est_27360 = glam_release!(__frontier_27228_est_27360, glam_args)
                    __frontier_alt_27252_size_27354 = glam_release!(__frontier_alt_27252_size_27354, glam_args)
                    __frontier_alt_27252_size_27356 = glam_release!(__frontier_alt_27252_size_27356, glam_args)
                    __unvisited_alt_27268_size_27355 = glam_release!(__unvisited_alt_27268_size_27355, glam_args)
                    __unvisited_alt_27268_stored_27359 = glam_release!(__unvisited_alt_27268_stored_27359, glam_args)
                    _G_size_27357 = glam_release!(_G_size_27357, glam_args)
                    if __frontier_27228_use_dense_27351[]
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
                        __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
                        __frontier_27228_alt_27316 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_27252, 0), finch_size(G, 1), ))
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_27228_alt_27316_nnz_count_27320_local_30357 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_27228_alt_27316_nnz_count_27320, ) = kernel_98285db0450548e197532f9b15e2eb53(_frontier_alt_27252, G, _unvisited_alt_27268, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_in_dense_27271, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, ____frontier_27228_alt_27316_nnz_count_27320_local_30357, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), finch_size(G, 1))
                        ____frontier_27228_alt_27316_nnz_count_27320_local_30357 = glam_release!(____frontier_27228_alt_27316_nnz_count_27320_local_30357, glam_args)
                        __frontier_27228_use_dense_27351 = glam_release!(__frontier_27228_use_dense_27351, glam_args)
                        ___frontier_27228_alt_27316_stored_27361 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
                        ___frontier_27228_alt_27316_stored_27362 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
                        ___frontier_27228_alt_27316_size_27363 = glam_size(__frontier_27228_alt_27316, 0)
                        ___frontier_27228_alt_27316_size_27364 = glam_size(__frontier_27228_alt_27316, 1)
                        __frontier_27228_use_dense_27351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_27228_to_sparse_27365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_to_sparse_27365, __frontier_27228_use_dense_27351, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2db3da4ccfe849aa904e34db8f4af380(___frontier_27228_alt_27316_stored_27361, ___frontier_27228_alt_27316_stored_27362, ___frontier_27228_alt_27316_size_27363, ___frontier_27228_alt_27316_size_27364, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_use_dense_27351, __frontier_27228_to_sparse_27365)
                        ___frontier_27228_alt_27316_size_27363 = glam_release!(___frontier_27228_alt_27316_size_27363, glam_args)
                        ___frontier_27228_alt_27316_size_27364 = glam_release!(___frontier_27228_alt_27316_size_27364, glam_args)
                        ___frontier_27228_alt_27316_stored_27361 = glam_release!(___frontier_27228_alt_27316_stored_27361, glam_args)
                        ___frontier_27228_alt_27316_stored_27362 = glam_release!(___frontier_27228_alt_27316_stored_27362, glam_args)
                        if __frontier_27228_to_sparse_27365[]
                            __frontier_27228_to_sparse_27365 = glam_release!(__frontier_27228_to_sparse_27365, glam_args)
                            _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                            _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27351, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1159fd8cfc84dc1a07e36b225faeb2e(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_use_dense_27351, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                        else
                            __frontier_27228_to_sparse_27365 = glam_release!(__frontier_27228_to_sparse_27365, glam_args)
                        end
                    else
                        _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                        _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27252, 0), finch_size(G, 1), ))
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27351, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d6fc8762268c4d8ca5a041090d5d25fe(_frontier_alt_27252, G, _unvisited_alt_27268, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27351, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _unvisited_in_dense_27271, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), finch_size(G, 1))
                    end
                    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f481f5bc49e64009aa99cc00872881cb(__frontier_27228_use_dense_27351, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_in_dense_27319)
                    __frontier_27228_use_dense_27351 = glam_release!(__frontier_27228_use_dense_27351, glam_args)
                else
                    _push_pull_condition_27251 = glam_release!(_push_pull_condition_27251, glam_args)
                    ___frontier_27228_alt_27316_size_27367 = glam_size(__frontier_27228_alt_27316, 0)
                    ___frontier_27228_alt_27316_size_27368 = glam_size(__frontier_27228_alt_27316, 1)
                    __frontier_alt_27252_size_27369 = glam_size(_frontier_alt_27252, 0)
                    __unvisited_alt_27268_size_27370 = glam_size(_unvisited_alt_27268, 0)
                    __G_T_27239_size_27371 = glam_size(_G_T_27239, 0)
                    __unvisited_alt_27268_stored_27372 = glam_dimension_size(_unvisited_alt_27268, 1)
                    __frontier_alt_27252_size_27373 = glam_size(_frontier_alt_27252, 1)
                    __frontier_27228_est_27375 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_27228_use_dense_27366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27366, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf3f185dfef74edca3ce83dc1405ac9a(__frontier_alt_27252_size_27369, __unvisited_alt_27268_size_27370, __G_T_27239_size_27371, __unvisited_alt_27268_stored_27372, __frontier_alt_27252_size_27373, __G_T_27239_stored_27374, ___frontier_27228_alt_27316_size_27367, ___frontier_27228_alt_27316_size_27368, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_est_27375, __frontier_27228_use_dense_27366)
                    ___frontier_27228_alt_27316_size_27367 = glam_release!(___frontier_27228_alt_27316_size_27367, glam_args)
                    ___frontier_27228_alt_27316_size_27368 = glam_release!(___frontier_27228_alt_27316_size_27368, glam_args)
                    __G_T_27239_size_27371 = glam_release!(__G_T_27239_size_27371, glam_args)
                    __frontier_27228_est_27375 = glam_release!(__frontier_27228_est_27375, glam_args)
                    __frontier_alt_27252_size_27369 = glam_release!(__frontier_alt_27252_size_27369, glam_args)
                    __frontier_alt_27252_size_27373 = glam_release!(__frontier_alt_27252_size_27373, glam_args)
                    __unvisited_alt_27268_size_27370 = glam_release!(__unvisited_alt_27268_size_27370, glam_args)
                    __unvisited_alt_27268_stored_27372 = glam_release!(__unvisited_alt_27268_stored_27372, glam_args)
                    if __frontier_27228_use_dense_27366[]
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
                        __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
                        __frontier_27228_alt_27316 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_27252, 0), finch_size(_G_T_27239, 0), ))
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_30798 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_27228_alt_27316_nnz_count_27320_local_30885 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_27228_alt_27316_nnz_count_27320, ) = kernel_5fa9c4b8eda84c75904f171e4a4b5b93(_frontier_alt_27252, _G_T_27239, _unvisited_alt_27268, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, _short_circuit_30798, ____frontier_27228_alt_27316_nnz_count_27320_local_30885, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), finch_size(_G_T_27239, 0))
                        ____frontier_27228_alt_27316_nnz_count_27320_local_30885 = glam_release!(____frontier_27228_alt_27316_nnz_count_27320_local_30885, glam_args)
                        __frontier_27228_use_dense_27366 = glam_release!(__frontier_27228_use_dense_27366, glam_args)
                        _short_circuit_30798 = glam_release!(_short_circuit_30798, glam_args)
                        ___frontier_27228_alt_27316_stored_27376 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
                        ___frontier_27228_alt_27316_stored_27377 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
                        ___frontier_27228_alt_27316_size_27378 = glam_size(__frontier_27228_alt_27316, 0)
                        ___frontier_27228_alt_27316_size_27379 = glam_size(__frontier_27228_alt_27316, 1)
                        __frontier_27228_use_dense_27366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_27228_to_sparse_27380 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_to_sparse_27380, __frontier_27228_use_dense_27366, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2db3da4ccfe849aa904e34db8f4af380(___frontier_27228_alt_27316_stored_27376, ___frontier_27228_alt_27316_stored_27377, ___frontier_27228_alt_27316_size_27378, ___frontier_27228_alt_27316_size_27379, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_use_dense_27366, __frontier_27228_to_sparse_27380)
                        ___frontier_27228_alt_27316_size_27378 = glam_release!(___frontier_27228_alt_27316_size_27378, glam_args)
                        ___frontier_27228_alt_27316_size_27379 = glam_release!(___frontier_27228_alt_27316_size_27379, glam_args)
                        ___frontier_27228_alt_27316_stored_27376 = glam_release!(___frontier_27228_alt_27316_stored_27376, glam_args)
                        ___frontier_27228_alt_27316_stored_27377 = glam_release!(___frontier_27228_alt_27316_stored_27377, glam_args)
                        if __frontier_27228_to_sparse_27380[]
                            __frontier_27228_to_sparse_27380 = glam_release!(__frontier_27228_to_sparse_27380, glam_args)
                            _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                            _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27366, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1159fd8cfc84dc1a07e36b225faeb2e(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_use_dense_27366, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                        else
                            __frontier_27228_to_sparse_27380 = glam_release!(__frontier_27228_to_sparse_27380, glam_args)
                        end
                    else
                        _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                        _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27252, 0), finch_size(_G_T_27239, 0), ))
                        _short_circuit_30888 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27366, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_945a5606a4a047bbbeca3a0419a8a7aa(_frontier_alt_27252, _G_T_27239, _unvisited_alt_27268, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27366, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, _short_circuit_30888, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), finch_size(_G_T_27239, 0))
                        _short_circuit_30888 = glam_release!(_short_circuit_30888, glam_args)
                    end
                    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f481f5bc49e64009aa99cc00872881cb(__frontier_27228_use_dense_27366, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_in_dense_27319)
                    __frontier_27228_use_dense_27366 = glam_release!(__frontier_27228_use_dense_27366, glam_args)
                end
            end
        else
            _frontier_in_dense_27255 = glam_release!(_frontier_in_dense_27255, glam_args)
            _init_arg_27235 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_27235_local_27981 = Finch.Scalar{0, Int64}(0)
            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2b685c2a14884a6b935523609d355f9a(paths, frontier, d, H, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, W, bc_update, nS0, unvisited, upd, _init_arg_27235, __init_arg_27235_local_27981, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_27235_local_27981 = glam_release!(__init_arg_27235_local_27981, glam_args)
            _init_arg_27235 = glam_release!(_init_arg_27235, glam_args)
            if _unvisited_in_dense_27271[]
                _unvisited_in_dense_27271 = glam_release!(_unvisited_in_dense_27271, glam_args)
                _unvisited_size_27295 = glam_size(unvisited, 0)
                _unvisited_size_27296 = glam_size(unvisited, 1)
                _unvisited_stored_27297 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                _unvisited_stored_27298 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                _unvisited_est_27299 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_27294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f6d403cccaf149c5b3c71c8550a40bc0(_unvisited_stored_27297, _unvisited_stored_27298, _unvisited_size_27295, _unvisited_size_27296, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_27299, _unvisited_use_dense_27294)
                _unvisited_est_27299 = glam_release!(_unvisited_est_27299, glam_args)
                _unvisited_size_27295 = glam_release!(_unvisited_size_27295, glam_args)
                _unvisited_size_27296 = glam_release!(_unvisited_size_27296, glam_args)
                _unvisited_stored_27297 = glam_release!(_unvisited_stored_27297, glam_args)
                _unvisited_stored_27298 = glam_release!(_unvisited_stored_27298, glam_args)
                if _unvisited_use_dense_27294[]
                    _unvisited_nnz_delta_31402 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_31402_local_31488 = Finch.Scalar{0, Int64}(0)
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_27272, ) = kernel_a7924d0d83c54f1089bdb1fa77318bfd(unvisited, frontier, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_27272, _unvisited_nnz_delta_31402, __unvisited_nnz_delta_31402_local_31488, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_31402_local_31488 = glam_release!(__unvisited_nnz_delta_31402_local_31488, glam_args)
                    _unvisited_nnz_delta_31402 = glam_release!(_unvisited_nnz_delta_31402, glam_args)
                    _unvisited_use_dense_27294 = glam_release!(_unvisited_use_dense_27294, glam_args)
                    _unvisited_stored_27300 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                    _unvisited_stored_27301 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                    _unvisited_size_27302 = glam_size(unvisited, 0)
                    _unvisited_size_27303 = glam_size(unvisited, 1)
                    _unvisited_use_dense_27294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_27304 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_to_sparse_27304, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3e3ae3f3614c43089104f21ef5b2ae2a(_unvisited_stored_27300, _unvisited_stored_27301, _unvisited_size_27302, _unvisited_size_27303, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_27294, _unvisited_to_sparse_27304)
                    _unvisited_size_27302 = glam_release!(_unvisited_size_27302, glam_args)
                    _unvisited_size_27303 = glam_release!(_unvisited_size_27303, glam_args)
                    _unvisited_stored_27300 = glam_release!(_unvisited_stored_27300, glam_args)
                    _unvisited_stored_27301 = glam_release!(_unvisited_stored_27301, glam_args)
                    if _unvisited_to_sparse_27304[]
                        _unvisited_to_sparse_27304 = glam_release!(_unvisited_to_sparse_27304, glam_args)
                        _unvisited_alt_27268 = glam_release!(_unvisited_alt_27268, glam_args)
                        _unvisited_alt_27268 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89cb057f67ac4c25ac21c22c7056d6bc(unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27268, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_27304 = glam_release!(_unvisited_to_sparse_27304, glam_args)
                    end
                else
                    _unvisited_alt_27268 = glam_release!(_unvisited_alt_27268, glam_args)
                    _unvisited_alt_27268 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9e82cb1453e143cba4ab2ba243c04bf6(unvisited, frontier, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_use_dense_27294, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_27268, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_27271 = glam_release!(_unvisited_in_dense_27271, glam_args)
                _unvisited_size_27305 = glam_size(unvisited, 0)
                _unvisited_size_27306 = glam_size(unvisited, 1)
                __unvisited_alt_27268_stored_27307 = glam_dimension_size(_unvisited_alt_27268, 0)
                __unvisited_alt_27268_stored_27308 = glam_dimension_size(_unvisited_alt_27268, 1)
                _unvisited_est_27309 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_27294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f6d403cccaf149c5b3c71c8550a40bc0(__unvisited_alt_27268_stored_27307, __unvisited_alt_27268_stored_27308, _unvisited_size_27305, _unvisited_size_27306, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_27309, _unvisited_use_dense_27294)
                __unvisited_alt_27268_stored_27307 = glam_release!(__unvisited_alt_27268_stored_27307, glam_args)
                __unvisited_alt_27268_stored_27308 = glam_release!(__unvisited_alt_27268_stored_27308, glam_args)
                _unvisited_est_27309 = glam_release!(_unvisited_est_27309, glam_args)
                _unvisited_size_27305 = glam_release!(_unvisited_size_27305, glam_args)
                _unvisited_size_27306 = glam_release!(_unvisited_size_27306, glam_args)
                if _unvisited_use_dense_27294[]
                    _unvisited_nnz_count_27272 = glam_release!(_unvisited_nnz_count_27272, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_27268, 0), finch_size(_unvisited_alt_27268, 1), ))
                    _unvisited_nnz_count_27272 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_27272_local_31912 = Finch.Scalar{0, Int64}(0)
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_27272, ) = kernel_45044f4d3bfa4aa58fbc64db837f9766(_unvisited_alt_27268, frontier, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_27272, __unvisited_nnz_count_27272_local_31912, finch_size(_unvisited_alt_27268, 0), finch_size(_unvisited_alt_27268, 1))
                    __unvisited_nnz_count_27272_local_31912 = glam_release!(__unvisited_nnz_count_27272_local_31912, glam_args)
                    _unvisited_use_dense_27294 = glam_release!(_unvisited_use_dense_27294, glam_args)
                    _unvisited_stored_27310 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                    _unvisited_stored_27311 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                    _unvisited_size_27312 = glam_size(unvisited, 0)
                    _unvisited_size_27313 = glam_size(unvisited, 1)
                    _unvisited_use_dense_27294 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_27314 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_to_sparse_27314, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3e3ae3f3614c43089104f21ef5b2ae2a(_unvisited_stored_27310, _unvisited_stored_27311, _unvisited_size_27312, _unvisited_size_27313, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_27294, _unvisited_to_sparse_27314)
                    _unvisited_size_27312 = glam_release!(_unvisited_size_27312, glam_args)
                    _unvisited_size_27313 = glam_release!(_unvisited_size_27313, glam_args)
                    _unvisited_stored_27310 = glam_release!(_unvisited_stored_27310, glam_args)
                    _unvisited_stored_27311 = glam_release!(_unvisited_stored_27311, glam_args)
                    if _unvisited_to_sparse_27314[]
                        _unvisited_to_sparse_27314 = glam_release!(_unvisited_to_sparse_27314, glam_args)
                        _unvisited_alt_27268 = glam_release!(_unvisited_alt_27268, glam_args)
                        _unvisited_alt_27268 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_89cb057f67ac4c25ac21c22c7056d6bc(unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_27268, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_27314 = glam_release!(_unvisited_to_sparse_27314, glam_args)
                    end
                else
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5a8f0aa66f054b8eacbdefc13f00a14a(_unvisited_alt_27268, frontier, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_use_dense_27294, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_27268, 0), finch_size(_unvisited_alt_27268, 1))
                end
            end
            _unvisited_in_dense_27271 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, _unvisited_use_dense_27294, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8659f3e163cc4088be060aedd7327470(_unvisited_use_dense_27294, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_27271)
            _frontier_stored_27240 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_27294[]
                _unvisited_use_dense_27294 = glam_release!(_unvisited_use_dense_27294, glam_args)
                _unvisited_stored_27241 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                _frontier_stored_27242 = glam_dimension_size(frontier, 1)
                _G_size_27243 = glam_size(G, 0)
                _unvisited_stored_27245 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                __G_T_27239_size_27246 = glam_size(_G_T_27239, 0)
                _frontier_size_27248 = glam_size(frontier, 1)
                _push_pull_cost_27249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_27250 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_27251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _push_pull_condition_27251, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5ddf7d586d4149e1ae40633fc355b24f(_frontier_stored_27240, _unvisited_stored_27241, _frontier_stored_27242, _G_size_27243, _G_stored_27244, _unvisited_stored_27245, __G_T_27239_size_27246, __G_T_27239_stored_27247, _frontier_size_27248, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_27249, _push_pull_cost_27250, _push_pull_condition_27251)
                __G_T_27239_size_27246 = glam_release!(__G_T_27239_size_27246, glam_args)
                _G_size_27243 = glam_release!(_G_size_27243, glam_args)
                _frontier_size_27248 = glam_release!(_frontier_size_27248, glam_args)
                _frontier_stored_27240 = glam_release!(_frontier_stored_27240, glam_args)
                _frontier_stored_27242 = glam_release!(_frontier_stored_27242, glam_args)
                _push_pull_cost_27249 = glam_release!(_push_pull_cost_27249, glam_args)
                _push_pull_cost_27250 = glam_release!(_push_pull_cost_27250, glam_args)
                _unvisited_stored_27241 = glam_release!(_unvisited_stored_27241, glam_args)
                _unvisited_stored_27245 = glam_release!(_unvisited_stored_27245, glam_args)
                if _push_pull_condition_27251[]
                    _push_pull_condition_27251 = glam_release!(_push_pull_condition_27251, glam_args)
                    ___frontier_27228_alt_27316_size_27382 = glam_size(__frontier_27228_alt_27316, 0)
                    ___frontier_27228_alt_27316_size_27383 = glam_size(__frontier_27228_alt_27316, 1)
                    _frontier_stored_27384 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_27385 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                    _frontier_stored_27386 = glam_dimension_size(frontier, 1)
                    _G_size_27387 = glam_size(G, 0)
                    _unvisited_stored_27389 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                    __frontier_27228_est_27390 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_27228_use_dense_27381 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27381, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0f1e577aa8a748d196ecfa25836fbf4f(_frontier_stored_27384, _unvisited_stored_27385, _frontier_stored_27386, _G_size_27387, _G_stored_27388, _unvisited_stored_27389, ___frontier_27228_alt_27316_size_27382, ___frontier_27228_alt_27316_size_27383, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_est_27390, __frontier_27228_use_dense_27381)
                    ___frontier_27228_alt_27316_size_27382 = glam_release!(___frontier_27228_alt_27316_size_27382, glam_args)
                    ___frontier_27228_alt_27316_size_27383 = glam_release!(___frontier_27228_alt_27316_size_27383, glam_args)
                    __frontier_27228_est_27390 = glam_release!(__frontier_27228_est_27390, glam_args)
                    _G_size_27387 = glam_release!(_G_size_27387, glam_args)
                    _frontier_stored_27384 = glam_release!(_frontier_stored_27384, glam_args)
                    _frontier_stored_27386 = glam_release!(_frontier_stored_27386, glam_args)
                    _unvisited_stored_27385 = glam_release!(_unvisited_stored_27385, glam_args)
                    _unvisited_stored_27389 = glam_release!(_unvisited_stored_27389, glam_args)
                    if __frontier_27228_use_dense_27381[]
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
                        __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
                        __frontier_27228_alt_27316 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_27228_alt_27316_nnz_count_27320_local_32448 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_27228_alt_27316_nnz_count_27320, ) = kernel_92e7c59d44d4410f8deafb2d52c6125e(frontier, G, unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, H, W, bc_update, d, nS0, paths, upd, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, ____frontier_27228_alt_27316_nnz_count_27320_local_32448, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_27228_alt_27316_nnz_count_27320_local_32448 = glam_release!(____frontier_27228_alt_27316_nnz_count_27320_local_32448, glam_args)
                        __frontier_27228_use_dense_27381 = glam_release!(__frontier_27228_use_dense_27381, glam_args)
                        ___frontier_27228_alt_27316_stored_27391 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
                        ___frontier_27228_alt_27316_stored_27392 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
                        ___frontier_27228_alt_27316_size_27393 = glam_size(__frontier_27228_alt_27316, 0)
                        ___frontier_27228_alt_27316_size_27394 = glam_size(__frontier_27228_alt_27316, 1)
                        __frontier_27228_use_dense_27381 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_27228_to_sparse_27395 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_to_sparse_27395, __frontier_27228_use_dense_27381, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2db3da4ccfe849aa904e34db8f4af380(___frontier_27228_alt_27316_stored_27391, ___frontier_27228_alt_27316_stored_27392, ___frontier_27228_alt_27316_size_27393, ___frontier_27228_alt_27316_size_27394, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_use_dense_27381, __frontier_27228_to_sparse_27395)
                        ___frontier_27228_alt_27316_size_27393 = glam_release!(___frontier_27228_alt_27316_size_27393, glam_args)
                        ___frontier_27228_alt_27316_size_27394 = glam_release!(___frontier_27228_alt_27316_size_27394, glam_args)
                        ___frontier_27228_alt_27316_stored_27391 = glam_release!(___frontier_27228_alt_27316_stored_27391, glam_args)
                        ___frontier_27228_alt_27316_stored_27392 = glam_release!(___frontier_27228_alt_27316_stored_27392, glam_args)
                        if __frontier_27228_to_sparse_27395[]
                            __frontier_27228_to_sparse_27395 = glam_release!(__frontier_27228_to_sparse_27395, glam_args)
                            _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                            _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27381, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1159fd8cfc84dc1a07e36b225faeb2e(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_use_dense_27381, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                        else
                            __frontier_27228_to_sparse_27395 = glam_release!(__frontier_27228_to_sparse_27395, glam_args)
                        end
                    else
                        _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                        _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27381, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_108d0aa85e194c0fa64b617dcc93b0eb(frontier, G, unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27381, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, H, W, bc_update, d, nS0, paths, upd, _frontier_27228, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f481f5bc49e64009aa99cc00872881cb(__frontier_27228_use_dense_27381, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_in_dense_27319)
                    __frontier_27228_use_dense_27381 = glam_release!(__frontier_27228_use_dense_27381, glam_args)
                else
                    _push_pull_condition_27251 = glam_release!(_push_pull_condition_27251, glam_args)
                    ___frontier_27228_alt_27316_size_27397 = glam_size(__frontier_27228_alt_27316, 0)
                    ___frontier_27228_alt_27316_size_27398 = glam_size(__frontier_27228_alt_27316, 1)
                    _frontier_stored_27399 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_27400 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 0)
                    __G_T_27239_size_27401 = glam_size(_G_T_27239, 0)
                    _unvisited_stored_27402 = glam_nnz(unvisited, _unvisited_nnz_count_27272, 1)
                    _frontier_stored_27403 = glam_dimension_size(frontier, 1)
                    _frontier_size_27405 = glam_size(frontier, 1)
                    __frontier_27228_est_27406 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_27228_use_dense_27396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27396, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8073b31d6a444a7b9dd2a5dab064c291(_frontier_stored_27399, _unvisited_stored_27400, __G_T_27239_size_27401, _unvisited_stored_27402, _frontier_stored_27403, __G_T_27239_stored_27404, _frontier_size_27405, ___frontier_27228_alt_27316_size_27397, ___frontier_27228_alt_27316_size_27398, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_est_27406, __frontier_27228_use_dense_27396)
                    ___frontier_27228_alt_27316_size_27397 = glam_release!(___frontier_27228_alt_27316_size_27397, glam_args)
                    ___frontier_27228_alt_27316_size_27398 = glam_release!(___frontier_27228_alt_27316_size_27398, glam_args)
                    __G_T_27239_size_27401 = glam_release!(__G_T_27239_size_27401, glam_args)
                    __frontier_27228_est_27406 = glam_release!(__frontier_27228_est_27406, glam_args)
                    _frontier_size_27405 = glam_release!(_frontier_size_27405, glam_args)
                    _frontier_stored_27399 = glam_release!(_frontier_stored_27399, glam_args)
                    _frontier_stored_27403 = glam_release!(_frontier_stored_27403, glam_args)
                    _unvisited_stored_27400 = glam_release!(_unvisited_stored_27400, glam_args)
                    _unvisited_stored_27402 = glam_release!(_unvisited_stored_27402, glam_args)
                    if __frontier_27228_use_dense_27396[]
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
                        __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
                        __frontier_27228_alt_27316 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_27239, 0), ))
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_32891 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_27228_alt_27316_nnz_count_27320_local_32978 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_27228_alt_27316_nnz_count_27320, ) = kernel_36a440b1aee74a7ab75c1de5df0db1dc(frontier, _G_T_27239, unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, upd, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, _short_circuit_32891, ____frontier_27228_alt_27316_nnz_count_27320_local_32978, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_27239, 0))
                        ____frontier_27228_alt_27316_nnz_count_27320_local_32978 = glam_release!(____frontier_27228_alt_27316_nnz_count_27320_local_32978, glam_args)
                        __frontier_27228_use_dense_27396 = glam_release!(__frontier_27228_use_dense_27396, glam_args)
                        _short_circuit_32891 = glam_release!(_short_circuit_32891, glam_args)
                        ___frontier_27228_alt_27316_stored_27407 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
                        ___frontier_27228_alt_27316_stored_27408 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
                        ___frontier_27228_alt_27316_size_27409 = glam_size(__frontier_27228_alt_27316, 0)
                        ___frontier_27228_alt_27316_size_27410 = glam_size(__frontier_27228_alt_27316, 1)
                        __frontier_27228_use_dense_27396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_27228_to_sparse_27411 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_to_sparse_27411, __frontier_27228_use_dense_27396, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2db3da4ccfe849aa904e34db8f4af380(___frontier_27228_alt_27316_stored_27407, ___frontier_27228_alt_27316_stored_27408, ___frontier_27228_alt_27316_size_27409, ___frontier_27228_alt_27316_size_27410, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_use_dense_27396, __frontier_27228_to_sparse_27411)
                        ___frontier_27228_alt_27316_size_27409 = glam_release!(___frontier_27228_alt_27316_size_27409, glam_args)
                        ___frontier_27228_alt_27316_size_27410 = glam_release!(___frontier_27228_alt_27316_size_27410, glam_args)
                        ___frontier_27228_alt_27316_stored_27407 = glam_release!(___frontier_27228_alt_27316_stored_27407, glam_args)
                        ___frontier_27228_alt_27316_stored_27408 = glam_release!(___frontier_27228_alt_27316_stored_27408, glam_args)
                        if __frontier_27228_to_sparse_27411[]
                            __frontier_27228_to_sparse_27411 = glam_release!(__frontier_27228_to_sparse_27411, glam_args)
                            _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                            _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27396, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1159fd8cfc84dc1a07e36b225faeb2e(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_use_dense_27396, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                        else
                            __frontier_27228_to_sparse_27411 = glam_release!(__frontier_27228_to_sparse_27411, glam_args)
                        end
                    else
                        _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                        _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_27239, 0), ))
                        _short_circuit_32981 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27396, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_262b520ffc1444f6824a206da54106b4(frontier, _G_T_27239, unvisited, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27396, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, upd, _frontier_27228, _short_circuit_32981, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_27239, 0))
                        _short_circuit_32981 = glam_release!(_short_circuit_32981, glam_args)
                    end
                    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f481f5bc49e64009aa99cc00872881cb(__frontier_27228_use_dense_27396, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_in_dense_27319)
                    __frontier_27228_use_dense_27396 = glam_release!(__frontier_27228_use_dense_27396, glam_args)
                end
            else
                _unvisited_use_dense_27294 = glam_release!(_unvisited_use_dense_27294, glam_args)
                _unvisited_stored_27241 = glam_dimension_size(_unvisited_alt_27268, 0)
                _frontier_stored_27242 = glam_dimension_size(frontier, 1)
                _G_size_27243 = glam_size(G, 0)
                _unvisited_stored_27245 = glam_dimension_size(_unvisited_alt_27268, 1)
                __G_T_27239_size_27246 = glam_size(_G_T_27239, 0)
                _frontier_size_27248 = glam_size(frontier, 1)
                _push_pull_cost_27249 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_27250 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_27251 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _push_pull_condition_27251, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_5ddf7d586d4149e1ae40633fc355b24f(_frontier_stored_27240, _unvisited_stored_27241, _frontier_stored_27242, _G_size_27243, _G_stored_27244, _unvisited_stored_27245, __G_T_27239_size_27246, __G_T_27239_stored_27247, _frontier_size_27248, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_27249, _push_pull_cost_27250, _push_pull_condition_27251)
                __G_T_27239_size_27246 = glam_release!(__G_T_27239_size_27246, glam_args)
                _G_size_27243 = glam_release!(_G_size_27243, glam_args)
                _frontier_size_27248 = glam_release!(_frontier_size_27248, glam_args)
                _frontier_stored_27240 = glam_release!(_frontier_stored_27240, glam_args)
                _frontier_stored_27242 = glam_release!(_frontier_stored_27242, glam_args)
                _push_pull_cost_27249 = glam_release!(_push_pull_cost_27249, glam_args)
                _push_pull_cost_27250 = glam_release!(_push_pull_cost_27250, glam_args)
                _unvisited_stored_27241 = glam_release!(_unvisited_stored_27241, glam_args)
                _unvisited_stored_27245 = glam_release!(_unvisited_stored_27245, glam_args)
                if _push_pull_condition_27251[]
                    _push_pull_condition_27251 = glam_release!(_push_pull_condition_27251, glam_args)
                    ___frontier_27228_alt_27316_size_27413 = glam_size(__frontier_27228_alt_27316, 0)
                    ___frontier_27228_alt_27316_size_27414 = glam_size(__frontier_27228_alt_27316, 1)
                    _frontier_stored_27415 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_27268_size_27416 = glam_size(_unvisited_alt_27268, 0)
                    _frontier_stored_27417 = glam_dimension_size(frontier, 1)
                    _G_size_27418 = glam_size(G, 0)
                    __unvisited_alt_27268_stored_27420 = glam_dimension_size(_unvisited_alt_27268, 1)
                    __frontier_27228_est_27421 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_27228_use_dense_27412 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27412, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cddb87f23acf4040ae105ce528473328(_frontier_stored_27415, __unvisited_alt_27268_size_27416, _frontier_stored_27417, _G_size_27418, _G_stored_27419, __unvisited_alt_27268_stored_27420, ___frontier_27228_alt_27316_size_27413, ___frontier_27228_alt_27316_size_27414, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_est_27421, __frontier_27228_use_dense_27412)
                    ___frontier_27228_alt_27316_size_27413 = glam_release!(___frontier_27228_alt_27316_size_27413, glam_args)
                    ___frontier_27228_alt_27316_size_27414 = glam_release!(___frontier_27228_alt_27316_size_27414, glam_args)
                    __frontier_27228_est_27421 = glam_release!(__frontier_27228_est_27421, glam_args)
                    __unvisited_alt_27268_size_27416 = glam_release!(__unvisited_alt_27268_size_27416, glam_args)
                    __unvisited_alt_27268_stored_27420 = glam_release!(__unvisited_alt_27268_stored_27420, glam_args)
                    _G_size_27418 = glam_release!(_G_size_27418, glam_args)
                    _frontier_stored_27415 = glam_release!(_frontier_stored_27415, glam_args)
                    _frontier_stored_27417 = glam_release!(_frontier_stored_27417, glam_args)
                    if __frontier_27228_use_dense_27412[]
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
                        __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
                        __frontier_27228_alt_27316 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_27228_alt_27316_nnz_count_27320_local_33607 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_27228_alt_27316_nnz_count_27320, ) = kernel_08fb67dce9784232aed198c17b4a6d9c(frontier, G, _unvisited_alt_27268, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_in_dense_27271, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, ____frontier_27228_alt_27316_nnz_count_27320_local_33607, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_27228_alt_27316_nnz_count_27320_local_33607 = glam_release!(____frontier_27228_alt_27316_nnz_count_27320_local_33607, glam_args)
                        __frontier_27228_use_dense_27412 = glam_release!(__frontier_27228_use_dense_27412, glam_args)
                        ___frontier_27228_alt_27316_stored_27422 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
                        ___frontier_27228_alt_27316_stored_27423 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
                        ___frontier_27228_alt_27316_size_27424 = glam_size(__frontier_27228_alt_27316, 0)
                        ___frontier_27228_alt_27316_size_27425 = glam_size(__frontier_27228_alt_27316, 1)
                        __frontier_27228_use_dense_27412 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_27228_to_sparse_27426 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_to_sparse_27426, __frontier_27228_use_dense_27412, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2db3da4ccfe849aa904e34db8f4af380(___frontier_27228_alt_27316_stored_27422, ___frontier_27228_alt_27316_stored_27423, ___frontier_27228_alt_27316_size_27424, ___frontier_27228_alt_27316_size_27425, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_use_dense_27412, __frontier_27228_to_sparse_27426)
                        ___frontier_27228_alt_27316_size_27424 = glam_release!(___frontier_27228_alt_27316_size_27424, glam_args)
                        ___frontier_27228_alt_27316_size_27425 = glam_release!(___frontier_27228_alt_27316_size_27425, glam_args)
                        ___frontier_27228_alt_27316_stored_27422 = glam_release!(___frontier_27228_alt_27316_stored_27422, glam_args)
                        ___frontier_27228_alt_27316_stored_27423 = glam_release!(___frontier_27228_alt_27316_stored_27423, glam_args)
                        if __frontier_27228_to_sparse_27426[]
                            __frontier_27228_to_sparse_27426 = glam_release!(__frontier_27228_to_sparse_27426, glam_args)
                            _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                            _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27412, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1159fd8cfc84dc1a07e36b225faeb2e(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_use_dense_27412, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                        else
                            __frontier_27228_to_sparse_27426 = glam_release!(__frontier_27228_to_sparse_27426, glam_args)
                        end
                    else
                        _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                        _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27412, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_33d435efc64c4983b0f3e77c7b403bc6(frontier, G, _unvisited_alt_27268, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27412, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_in_dense_27271, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_27228, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f481f5bc49e64009aa99cc00872881cb(__frontier_27228_use_dense_27412, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_in_dense_27319)
                    __frontier_27228_use_dense_27412 = glam_release!(__frontier_27228_use_dense_27412, glam_args)
                else
                    _push_pull_condition_27251 = glam_release!(_push_pull_condition_27251, glam_args)
                    ___frontier_27228_alt_27316_size_27428 = glam_size(__frontier_27228_alt_27316, 0)
                    ___frontier_27228_alt_27316_size_27429 = glam_size(__frontier_27228_alt_27316, 1)
                    _frontier_stored_27430 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_27268_size_27431 = glam_size(_unvisited_alt_27268, 0)
                    __G_T_27239_size_27432 = glam_size(_G_T_27239, 0)
                    __unvisited_alt_27268_stored_27433 = glam_dimension_size(_unvisited_alt_27268, 1)
                    _frontier_stored_27434 = glam_dimension_size(frontier, 1)
                    _frontier_size_27436 = glam_size(frontier, 1)
                    __frontier_27228_est_27437 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_27228_use_dense_27427 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27427, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_79b6d2b8cd3c44b39c93ccd3ca90b2af(_frontier_stored_27430, __unvisited_alt_27268_size_27431, __G_T_27239_size_27432, __unvisited_alt_27268_stored_27433, _frontier_stored_27434, __G_T_27239_stored_27435, _frontier_size_27436, ___frontier_27228_alt_27316_size_27428, ___frontier_27228_alt_27316_size_27429, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_est_27437, __frontier_27228_use_dense_27427)
                    ___frontier_27228_alt_27316_size_27428 = glam_release!(___frontier_27228_alt_27316_size_27428, glam_args)
                    ___frontier_27228_alt_27316_size_27429 = glam_release!(___frontier_27228_alt_27316_size_27429, glam_args)
                    __G_T_27239_size_27432 = glam_release!(__G_T_27239_size_27432, glam_args)
                    __frontier_27228_est_27437 = glam_release!(__frontier_27228_est_27437, glam_args)
                    __unvisited_alt_27268_size_27431 = glam_release!(__unvisited_alt_27268_size_27431, glam_args)
                    __unvisited_alt_27268_stored_27433 = glam_release!(__unvisited_alt_27268_stored_27433, glam_args)
                    _frontier_size_27436 = glam_release!(_frontier_size_27436, glam_args)
                    _frontier_stored_27430 = glam_release!(_frontier_stored_27430, glam_args)
                    _frontier_stored_27434 = glam_release!(_frontier_stored_27434, glam_args)
                    if __frontier_27228_use_dense_27427[]
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
                        __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
                        __frontier_27228_alt_27316 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_27239, 0), ))
                        ___frontier_27228_alt_27316_nnz_count_27320 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_34050 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_27228_alt_27316_nnz_count_27320_local_34137 = Finch.Scalar{0, Int64}(0)
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_27228_alt_27316_nnz_count_27320, ) = kernel_4e10fd7845fc4639b1c1ae9e487bdb22(frontier, _G_T_27239, _unvisited_alt_27268, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, _short_circuit_34050, ____frontier_27228_alt_27316_nnz_count_27320_local_34137, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_27239, 0))
                        ____frontier_27228_alt_27316_nnz_count_27320_local_34137 = glam_release!(____frontier_27228_alt_27316_nnz_count_27320_local_34137, glam_args)
                        __frontier_27228_use_dense_27427 = glam_release!(__frontier_27228_use_dense_27427, glam_args)
                        _short_circuit_34050 = glam_release!(_short_circuit_34050, glam_args)
                        ___frontier_27228_alt_27316_stored_27438 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
                        ___frontier_27228_alt_27316_stored_27439 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
                        ___frontier_27228_alt_27316_size_27440 = glam_size(__frontier_27228_alt_27316, 0)
                        ___frontier_27228_alt_27316_size_27441 = glam_size(__frontier_27228_alt_27316, 1)
                        __frontier_27228_use_dense_27427 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_27228_to_sparse_27442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_to_sparse_27442, __frontier_27228_use_dense_27427, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2db3da4ccfe849aa904e34db8f4af380(___frontier_27228_alt_27316_stored_27438, ___frontier_27228_alt_27316_stored_27439, ___frontier_27228_alt_27316_size_27440, ___frontier_27228_alt_27316_size_27441, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_use_dense_27427, __frontier_27228_to_sparse_27442)
                        ___frontier_27228_alt_27316_size_27440 = glam_release!(___frontier_27228_alt_27316_size_27440, glam_args)
                        ___frontier_27228_alt_27316_size_27441 = glam_release!(___frontier_27228_alt_27316_size_27441, glam_args)
                        ___frontier_27228_alt_27316_stored_27438 = glam_release!(___frontier_27228_alt_27316_stored_27438, glam_args)
                        ___frontier_27228_alt_27316_stored_27439 = glam_release!(___frontier_27228_alt_27316_stored_27439, glam_args)
                        if __frontier_27228_to_sparse_27442[]
                            __frontier_27228_to_sparse_27442 = glam_release!(__frontier_27228_to_sparse_27442, glam_args)
                            _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                            _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27427, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1159fd8cfc84dc1a07e36b225faeb2e(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_use_dense_27427, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_27228, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                        else
                            __frontier_27228_to_sparse_27442 = glam_release!(__frontier_27228_to_sparse_27442, glam_args)
                        end
                    else
                        _frontier_27228 = glam_release!(_frontier_27228, glam_args)
                        _frontier_27228 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_27239, 0), ))
                        _short_circuit_34140 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27427, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2889cd94d2bd41979a36bf9d0946f86d(frontier, _G_T_27239, _unvisited_alt_27268, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_use_dense_27427, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_27228, _short_circuit_34140, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_27239, 0))
                        _short_circuit_34140 = glam_release!(_short_circuit_34140, glam_args)
                    end
                    __frontier_27228_in_dense_27319 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f481f5bc49e64009aa99cc00872881cb(__frontier_27228_use_dense_27427, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_27228_in_dense_27319)
                    __frontier_27228_use_dense_27427 = glam_release!(__frontier_27228_use_dense_27427, glam_args)
                end
            end
        end
        __frontier_alt_27252_size_27258 = glam_size(_frontier_alt_27252, 0)
        __frontier_alt_27252_size_27259 = glam_size(_frontier_alt_27252, 1)
        if __frontier_27228_in_dense_27319[]
            __frontier_27228_stored_27260 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 0)
            __frontier_27228_stored_27261 = glam_nnz(__frontier_27228_alt_27316, ___frontier_27228_alt_27316_nnz_count_27320, 1)
            _frontier_est_27262 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_27257 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_32970d56aef74adcabb9b0948542acd0(__frontier_27228_stored_27260, __frontier_27228_stored_27261, __frontier_alt_27252_size_27258, __frontier_alt_27252_size_27259, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_27262, _frontier_use_dense_27257)
            __frontier_27228_stored_27260 = glam_release!(__frontier_27228_stored_27260, glam_args)
            __frontier_27228_stored_27261 = glam_release!(__frontier_27228_stored_27261, glam_args)
            __frontier_alt_27252_size_27258 = glam_release!(__frontier_alt_27252_size_27258, glam_args)
            __frontier_alt_27252_size_27259 = glam_release!(__frontier_alt_27252_size_27259, glam_args)
            _frontier_est_27262 = glam_release!(_frontier_est_27262, glam_args)
            if _frontier_use_dense_27257[]
                __frontier_alt_27252_nnz_count_27256 = glam_release!(__frontier_alt_27252_nnz_count_27256, glam_args)
                _frontier_alt_27252 = glam_release!(_frontier_alt_27252, glam_args)
                _frontier_alt_27252 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                __frontier_alt_27252_nnz_count_27256 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_27252_nnz_count_27256_local_34747 = Finch.Scalar{0, Int64}(0)
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_27252_nnz_count_27256, ) = kernel_39444c1fe9984c0b97600287a454290a(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, ___frontier_alt_27252_nnz_count_27256_local_34747, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                ___frontier_alt_27252_nnz_count_27256_local_34747 = glam_release!(___frontier_alt_27252_nnz_count_27256_local_34747, glam_args)
                _frontier_use_dense_27257 = glam_release!(_frontier_use_dense_27257, glam_args)
                __frontier_alt_27252_stored_27263 = glam_nnz(_frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, 0)
                __frontier_alt_27252_stored_27264 = glam_nnz(_frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, 1)
                __frontier_alt_27252_size_27265 = glam_size(_frontier_alt_27252, 0)
                __frontier_alt_27252_size_27266 = glam_size(_frontier_alt_27252, 1)
                _frontier_use_dense_27257 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_27267 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_to_sparse_27267, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4ca3d197a97146b188e1e4b75803501d(__frontier_alt_27252_stored_27263, __frontier_alt_27252_stored_27264, __frontier_alt_27252_size_27265, __frontier_alt_27252_size_27266, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_27257, _frontier_to_sparse_27267)
                __frontier_alt_27252_size_27265 = glam_release!(__frontier_alt_27252_size_27265, glam_args)
                __frontier_alt_27252_size_27266 = glam_release!(__frontier_alt_27252_size_27266, glam_args)
                __frontier_alt_27252_stored_27263 = glam_release!(__frontier_alt_27252_stored_27263, glam_args)
                __frontier_alt_27252_stored_27264 = glam_release!(__frontier_alt_27252_stored_27264, glam_args)
                if _frontier_to_sparse_27267[]
                    _frontier_to_sparse_27267 = glam_release!(_frontier_to_sparse_27267, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15b5a99b66ad48f895c5d5d7592bc0dc(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
                else
                    _frontier_to_sparse_27267 = glam_release!(_frontier_to_sparse_27267, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1), ))
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_15b5a99b66ad48f895c5d5d7592bc0dc(__frontier_27228_alt_27316, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_27228_alt_27316, 0), finch_size(__frontier_27228_alt_27316, 1))
            end
        else
            __frontier_27228_stored_27260 = glam_dimension_size(_frontier_27228, 0)
            __frontier_27228_stored_27261 = glam_dimension_size(_frontier_27228, 1)
            _frontier_est_27262 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_27257 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_32970d56aef74adcabb9b0948542acd0(__frontier_27228_stored_27260, __frontier_27228_stored_27261, __frontier_alt_27252_size_27258, __frontier_alt_27252_size_27259, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_27262, _frontier_use_dense_27257)
            __frontier_27228_stored_27260 = glam_release!(__frontier_27228_stored_27260, glam_args)
            __frontier_27228_stored_27261 = glam_release!(__frontier_27228_stored_27261, glam_args)
            __frontier_alt_27252_size_27258 = glam_release!(__frontier_alt_27252_size_27258, glam_args)
            __frontier_alt_27252_size_27259 = glam_release!(__frontier_alt_27252_size_27259, glam_args)
            _frontier_est_27262 = glam_release!(_frontier_est_27262, glam_args)
            if _frontier_use_dense_27257[]
                __frontier_alt_27252_nnz_count_27256 = glam_release!(__frontier_alt_27252_nnz_count_27256, glam_args)
                _frontier_alt_27252 = glam_release!(_frontier_alt_27252, glam_args)
                _frontier_alt_27252 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_27228, 0), finch_size(_frontier_27228, 1), ))
                __frontier_alt_27252_nnz_count_27256 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_27252_nnz_count_27256_local_35191 = Finch.Scalar{0, Int64}(0)
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_27252_nnz_count_27256, ) = kernel_d7e7a1e3cf384528ba20574f2de9ece4(_frontier_27228, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, ___frontier_alt_27252_nnz_count_27256_local_35191, finch_size(_frontier_27228, 0), finch_size(_frontier_27228, 1))
                ___frontier_alt_27252_nnz_count_27256_local_35191 = glam_release!(___frontier_alt_27252_nnz_count_27256_local_35191, glam_args)
                _frontier_use_dense_27257 = glam_release!(_frontier_use_dense_27257, glam_args)
                __frontier_alt_27252_stored_27263 = glam_nnz(_frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, 0)
                __frontier_alt_27252_stored_27264 = glam_nnz(_frontier_alt_27252, __frontier_alt_27252_nnz_count_27256, 1)
                __frontier_alt_27252_size_27265 = glam_size(_frontier_alt_27252, 0)
                __frontier_alt_27252_size_27266 = glam_size(_frontier_alt_27252, 1)
                _frontier_use_dense_27257 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_27267 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_to_sparse_27267, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4ca3d197a97146b188e1e4b75803501d(__frontier_alt_27252_stored_27263, __frontier_alt_27252_stored_27264, __frontier_alt_27252_size_27265, __frontier_alt_27252_size_27266, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_27257, _frontier_to_sparse_27267)
                __frontier_alt_27252_size_27265 = glam_release!(__frontier_alt_27252_size_27265, glam_args)
                __frontier_alt_27252_size_27266 = glam_release!(__frontier_alt_27252_size_27266, glam_args)
                __frontier_alt_27252_stored_27263 = glam_release!(__frontier_alt_27252_stored_27263, glam_args)
                __frontier_alt_27252_stored_27264 = glam_release!(__frontier_alt_27252_stored_27264, glam_args)
                if _frontier_to_sparse_27267[]
                    _frontier_to_sparse_27267 = glam_release!(_frontier_to_sparse_27267, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1), ))
                    (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_6d225f0c2a254e0991b4faaeba687c43(_frontier_alt_27252, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1))
                else
                    _frontier_to_sparse_27267 = glam_release!(_frontier_to_sparse_27267, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_27228, 0), finch_size(_frontier_27228, 1), ))
                (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a01f558144747c48a5eabcf1918fd8c(_frontier_27228, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_alt_27252, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_27228, 0), finch_size(_frontier_27228, 1))
            end
        end
        _frontier_in_dense_27255 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _frontier_use_dense_27257, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_700dee1cd57a4183879684a0ee9c307f(_frontier_use_dense_27257, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_27255)
        if _frontier_use_dense_27257[]
            _frontier_use_dense_27257 = glam_release!(_frontier_use_dense_27257, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35544 = Finch.Scalar{false, Bool}(false)
            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_677b24a465f443d6a822850fdacae7bc(_frontier_alt_27252, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35544, finch_size(_frontier_alt_27252, 0), finch_size(_frontier_alt_27252, 1))
            _nonempty_local_35544 = glam_release!(_nonempty_local_35544, glam_args)
        else
            _frontier_use_dense_27257 = glam_release!(_frontier_use_dense_27257, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35634 = Finch.Scalar{false, Bool}(false)
            (__G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_f30e91aee5394b04b7451318afa86aa1(frontier, __G_T_27239_stored_27247, __G_T_27239_stored_27344, __G_T_27239_stored_27374, __G_T_27239_stored_27404, __G_T_27239_stored_27435, __frontier_27228_alt_27316, __frontier_27228_in_dense_27319, _G_T_27239, _G_stored_27244, _G_stored_27328, _G_stored_27358, _G_stored_27388, _G_stored_27419, _frontier_27228, _frontier_alt_27252, _frontier_in_dense_27255, _unvisited_alt_27268, _unvisited_in_dense_27271, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35634, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_35634 = glam_release!(_nonempty_local_35634, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_27228_alt_27316_nnz_count_27320 = glam_release!(___frontier_27228_alt_27316_nnz_count_27320, glam_args)
    __G_T_27239_stored_27247 = glam_release!(__G_T_27239_stored_27247, glam_args)
    __G_T_27239_stored_27344 = glam_release!(__G_T_27239_stored_27344, glam_args)
    __G_T_27239_stored_27374 = glam_release!(__G_T_27239_stored_27374, glam_args)
    __G_T_27239_stored_27404 = glam_release!(__G_T_27239_stored_27404, glam_args)
    __G_T_27239_stored_27435 = glam_release!(__G_T_27239_stored_27435, glam_args)
    __frontier_27228_alt_27316 = glam_release!(__frontier_27228_alt_27316, glam_args)
    __frontier_alt_27252_nnz_count_27256 = glam_release!(__frontier_alt_27252_nnz_count_27256, glam_args)
    _G_T_27239 = glam_release!(_G_T_27239, glam_args)
    _G_stored_27244 = glam_release!(_G_stored_27244, glam_args)
    _G_stored_27328 = glam_release!(_G_stored_27328, glam_args)
    _G_stored_27358 = glam_release!(_G_stored_27358, glam_args)
    _G_stored_27388 = glam_release!(_G_stored_27388, glam_args)
    _G_stored_27419 = glam_release!(_G_stored_27419, glam_args)
    _frontier_27228 = glam_release!(_frontier_27228, glam_args)
    _frontier_alt_27252 = glam_release!(_frontier_alt_27252, glam_args)
    _unvisited_alt_27268 = glam_release!(_unvisited_alt_27268, glam_args)
    _unvisited_nnz_count_27272 = glam_release!(_unvisited_nnz_count_27272, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_27255[]
        _frontier_in_dense_27255 = glam_release!(_frontier_in_dense_27255, glam_args)
    else
        _frontier_in_dense_27255 = glam_release!(_frontier_in_dense_27255, glam_args)
    end
    _unvisited_in_alt_27315 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_27228_in_dense_27319, _unvisited_in_alt_27315, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_322095dc3b2a41998a010485b94a3441(_unvisited_in_dense_27271, __frontier_27228_in_dense_27319, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_27315)
    _unvisited_in_dense_27271 = glam_release!(_unvisited_in_dense_27271, glam_args)
    if _unvisited_in_alt_27315[]
        _unvisited_in_alt_27315 = glam_release!(_unvisited_in_alt_27315, glam_args)
    else
        _unvisited_in_alt_27315 = glam_release!(_unvisited_in_alt_27315, glam_args)
    end
    if __frontier_27228_in_dense_27319[]
        __frontier_27228_in_dense_27319 = glam_release!(__frontier_27228_in_dense_27319, glam_args)
    else
        __frontier_27228_in_dense_27319 = glam_release!(__frontier_27228_in_dense_27319, glam_args)
    end
    _condition_27236 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_27236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f9f0ce790d52476697eae948336a76f7(bc_update, d, G, H, W, nS0, paths, upd, _condition_27236, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_27444 = glam_size(W, 0)
    _init_arg_27445 = glam_size(W, 1)
    _W_alt_27443 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27444[]) * Int(_init_arg_27445[]))), Int(_init_arg_27445[])), Int(_init_arg_27444[])))
    _init_arg_27444 = glam_release!(_init_arg_27444, glam_args)
    _init_arg_27445 = glam_release!(_init_arg_27445, glam_args)
    __W_alt_27443_nnz_count_27447 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_27443_nnz_count_27447 = glam_release!(__W_alt_27443_nnz_count_27447, glam_args)
    _W_in_dense_27446 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_27443, _W_in_dense_27446, _condition_27236, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ac2d80a592f142fb9ce9f663d4bb6e3b(_W_alt_27443, _condition_27236, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_27446)
    _init_arg_27460 = glam_size(upd, 0)
    _init_arg_27461 = glam_size(upd, 1)
    _upd_alt_27459 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27460[]) * Int(_init_arg_27461[]))), Int(_init_arg_27461[])), Int(_init_arg_27460[])))
    _init_arg_27460 = glam_release!(_init_arg_27460, glam_args)
    _init_arg_27461 = glam_release!(_init_arg_27461, glam_args)
    __upd_alt_27459_nnz_count_27463 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_27459_nnz_count_27463 = glam_release!(__upd_alt_27459_nnz_count_27463, glam_args)
    _upd_in_dense_27462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_27443, _W_in_dense_27446, _condition_27236, _upd_alt_27459, _upd_in_dense_27462, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ffa0f144022040e3a57baf0bf4e4a85e(_W_alt_27443, _W_in_dense_27446, _condition_27236, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27462)
    while _condition_27236[]
        _condition_27236 = glam_release!(_condition_27236, glam_args)
        _H_size_27223 = glam_size(H, 1)
        _W_in_dense_27446 = glam_release!(_W_in_dense_27446, glam_args)
        _upd_in_dense_27462 = glam_release!(_upd_in_dense_27462, glam_args)
        _H_size_27224 = glam_size(H, 2)
        _H_slice_27222 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_27224[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_27223[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_27223[])))
        _init_arg_27237 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_27237_local_35834 = Finch.Scalar{0, Int64}(0)
        (_H_size_27223, _H_size_27224, _H_slice_27222, _W_alt_27443, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_149c67ddd18d4f349f2eaa458df0f81f(d, _H_slice_27222, H, _H_size_27223, _H_size_27224, _W_alt_27443, _upd_alt_27459, G, W, bc_update, nS0, paths, upd, _init_arg_27237, __init_arg_27237_local_35834, finch_size(H, 1), finch_size(H, 2))
        __init_arg_27237_local_35834 = glam_release!(__init_arg_27237_local_35834, glam_args)
        _init_arg_27237 = glam_release!(_init_arg_27237, glam_args)
        __W_alt_27443_size_27449 = glam_size(_W_alt_27443, 0)
        __W_alt_27443_size_27450 = glam_size(_W_alt_27443, 1)
        __H_slice_27222_stored_27451 = glam_dimension_size(_H_slice_27222, 0)
        __H_slice_27222_stored_27452 = glam_dimension_size(_H_slice_27222, 1)
        _W_est_27453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_27448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_27223, _H_size_27224, _H_slice_27222, _W_alt_27443, _W_use_dense_27448, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_34179f9369ac444e9b41030fce4972b4(__H_slice_27222_stored_27451, __H_slice_27222_stored_27452, __W_alt_27443_size_27449, __W_alt_27443_size_27450, _H_size_27223, _H_size_27224, _H_slice_27222, _W_alt_27443, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _W_est_27453, _W_use_dense_27448)
        __H_slice_27222_stored_27451 = glam_release!(__H_slice_27222_stored_27451, glam_args)
        __H_slice_27222_stored_27452 = glam_release!(__H_slice_27222_stored_27452, glam_args)
        __W_alt_27443_size_27449 = glam_release!(__W_alt_27443_size_27449, glam_args)
        __W_alt_27443_size_27450 = glam_release!(__W_alt_27443_size_27450, glam_args)
        _W_est_27453 = glam_release!(_W_est_27453, glam_args)
        if _W_use_dense_27448[]
            _W_alt_27443 = glam_release!(_W_alt_27443, glam_args)
            _W_alt_27443 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_27222, 0), finch_size(_H_slice_27222, 1), ))
            __W_alt_27443_nnz_count_27447 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_27443_nnz_count_27447_local_35943 = Finch.Scalar{0, Int64}(0)
            (_H_size_27223, _H_size_27224, _W_alt_27443, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_27443_nnz_count_27447, ) = kernel_059267c02e664190a85c242c9b9e0c10(_H_slice_27222, bc_update, paths, _H_size_27223, _H_size_27224, _upd_alt_27459, G, H, W, d, nS0, upd, _W_alt_27443, __W_alt_27443_nnz_count_27447, ___W_alt_27443_nnz_count_27447_local_35943, finch_size(_H_slice_27222, 0), finch_size(_H_slice_27222, 1))
            ___W_alt_27443_nnz_count_27447_local_35943 = glam_release!(___W_alt_27443_nnz_count_27447_local_35943, glam_args)
            _H_slice_27222 = glam_release!(_H_slice_27222, glam_args)
            _W_use_dense_27448 = glam_release!(_W_use_dense_27448, glam_args)
            __W_alt_27443_stored_27454 = glam_nnz(_W_alt_27443, __W_alt_27443_nnz_count_27447, 0)
            __W_alt_27443_stored_27455 = glam_nnz(_W_alt_27443, __W_alt_27443_nnz_count_27447, 1)
            __W_alt_27443_nnz_count_27447 = glam_release!(__W_alt_27443_nnz_count_27447, glam_args)
            __W_alt_27443_size_27456 = glam_size(_W_alt_27443, 0)
            __W_alt_27443_size_27457 = glam_size(_W_alt_27443, 1)
            _W_use_dense_27448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_27458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_27223, _H_size_27224, _W_alt_27443, _W_to_sparse_27458, _W_use_dense_27448, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5350493056e6403a99c0d51ed2af39ad(__W_alt_27443_stored_27454, __W_alt_27443_stored_27455, __W_alt_27443_size_27456, __W_alt_27443_size_27457, _H_size_27223, _H_size_27224, _W_alt_27443, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_27448, _W_to_sparse_27458)
            __W_alt_27443_size_27456 = glam_release!(__W_alt_27443_size_27456, glam_args)
            __W_alt_27443_size_27457 = glam_release!(__W_alt_27443_size_27457, glam_args)
            __W_alt_27443_stored_27454 = glam_release!(__W_alt_27443_stored_27454, glam_args)
            __W_alt_27443_stored_27455 = glam_release!(__W_alt_27443_stored_27455, glam_args)
            if _W_to_sparse_27458[]
                _W_to_sparse_27458 = glam_release!(_W_to_sparse_27458, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_27443, 0), finch_size(_W_alt_27443, 1), ))
                (_H_size_27223, _H_size_27224, _W_alt_27443, _W_use_dense_27448, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c63559bce1d24ddf9c79f3b188983a79(_W_alt_27443, _H_size_27223, _H_size_27224, _W_use_dense_27448, _upd_alt_27459, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_27443, 0), finch_size(_W_alt_27443, 1))
            else
                _W_to_sparse_27458 = glam_release!(_W_to_sparse_27458, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_27222, 0), finch_size(_H_slice_27222, 1), ))
            (_H_size_27223, _H_size_27224, _W_alt_27443, _W_use_dense_27448, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3a5fc283eeaf4786a6265dee5555020b(_H_slice_27222, bc_update, paths, _H_size_27223, _H_size_27224, _W_alt_27443, _W_use_dense_27448, _upd_alt_27459, G, H, d, nS0, upd, W, finch_size(_H_slice_27222, 0), finch_size(_H_slice_27222, 1))
            _H_slice_27222 = glam_release!(_H_slice_27222, glam_args)
        end
        _W_in_dense_27446 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_27223, _H_size_27224, _W_alt_27443, _W_in_dense_27446, _W_use_dense_27448, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c4fcf1b797f2484b8973ffe3fc07eb46(_W_use_dense_27448, _H_size_27223, _H_size_27224, _W_alt_27443, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_27446)
        _H_slice_27225 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_27224[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_27223[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_27223[])))
        _H_size_27223 = glam_release!(_H_size_27223, glam_args)
        _H_size_27224 = glam_release!(_H_size_27224, glam_args)
        _init_arg_27238 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_27238_local_36187 = Finch.Scalar{0, Int64}(0)
        (_H_slice_27225, _W_alt_27443, _W_in_dense_27446, _W_use_dense_27448, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_5f1edf7ec0894ccbb8a19baf05b54743(d, _H_slice_27225, H, _W_alt_27443, _W_in_dense_27446, _W_use_dense_27448, _upd_alt_27459, G, W, bc_update, nS0, paths, upd, _init_arg_27238, __init_arg_27238_local_36187, finch_size(H, 1), finch_size(H, 2))
        __init_arg_27238_local_36187 = glam_release!(__init_arg_27238_local_36187, glam_args)
        _init_arg_27238 = glam_release!(_init_arg_27238, glam_args)
        if _W_use_dense_27448[]
            _W_use_dense_27448 = glam_release!(_W_use_dense_27448, glam_args)
            __upd_alt_27459_size_27465 = glam_size(_upd_alt_27459, 0)
            __upd_alt_27459_size_27466 = glam_size(_upd_alt_27459, 1)
            __H_slice_27225_stored_27467 = glam_dimension_size(_H_slice_27225, 0)
            __H_slice_27225_stored_27468 = glam_dimension_size(_H_slice_27225, 1)
            _upd_est_27469 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_27464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_27225, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_use_dense_27464, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_12b6902d424c48bdaa127c6930451af1(__H_slice_27225_stored_27467, __H_slice_27225_stored_27468, __upd_alt_27459_size_27465, __upd_alt_27459_size_27466, _H_slice_27225, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_27469, _upd_use_dense_27464)
            __H_slice_27225_stored_27467 = glam_release!(__H_slice_27225_stored_27467, glam_args)
            __H_slice_27225_stored_27468 = glam_release!(__H_slice_27225_stored_27468, glam_args)
            __upd_alt_27459_size_27465 = glam_release!(__upd_alt_27459_size_27465, glam_args)
            __upd_alt_27459_size_27466 = glam_release!(__upd_alt_27459_size_27466, glam_args)
            _upd_est_27469 = glam_release!(_upd_est_27469, glam_args)
            if _upd_use_dense_27464[]
                _upd_alt_27459 = glam_release!(_upd_alt_27459, glam_args)
                _upd_alt_27459 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_27225, 0), finch_size(_H_slice_27225, 1), ))
                __upd_alt_27459_nnz_count_27463 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_27459_nnz_count_27463_local_36295 = Finch.Scalar{0, Int64}(0)
                (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_27459_nnz_count_27463, ) = kernel_c3beeca3c73a4cc0b6ff8d05a54907c6(_H_slice_27225, G, _W_alt_27443, _W_in_dense_27446, H, W, bc_update, d, nS0, paths, upd, _upd_alt_27459, __upd_alt_27459_nnz_count_27463, ___upd_alt_27459_nnz_count_27463_local_36295, finch_size(_H_slice_27225, 0), finch_size(_H_slice_27225, 1), finch_size(G, 1))
                ___upd_alt_27459_nnz_count_27463_local_36295 = glam_release!(___upd_alt_27459_nnz_count_27463_local_36295, glam_args)
                _H_slice_27225 = glam_release!(_H_slice_27225, glam_args)
                _upd_use_dense_27464 = glam_release!(_upd_use_dense_27464, glam_args)
                __upd_alt_27459_stored_27470 = glam_nnz(_upd_alt_27459, __upd_alt_27459_nnz_count_27463, 0)
                __upd_alt_27459_stored_27471 = glam_nnz(_upd_alt_27459, __upd_alt_27459_nnz_count_27463, 1)
                __upd_alt_27459_nnz_count_27463 = glam_release!(__upd_alt_27459_nnz_count_27463, glam_args)
                __upd_alt_27459_size_27472 = glam_size(_upd_alt_27459, 0)
                __upd_alt_27459_size_27473 = glam_size(_upd_alt_27459, 1)
                _upd_use_dense_27464 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_27474 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_to_sparse_27474, _upd_use_dense_27464, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_73e2d598754f4428aa2c08d5b816dc1f(__upd_alt_27459_stored_27470, __upd_alt_27459_stored_27471, __upd_alt_27459_size_27472, __upd_alt_27459_size_27473, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_27464, _upd_to_sparse_27474)
                __upd_alt_27459_size_27472 = glam_release!(__upd_alt_27459_size_27472, glam_args)
                __upd_alt_27459_size_27473 = glam_release!(__upd_alt_27459_size_27473, glam_args)
                __upd_alt_27459_stored_27470 = glam_release!(__upd_alt_27459_stored_27470, glam_args)
                __upd_alt_27459_stored_27471 = glam_release!(__upd_alt_27459_stored_27471, glam_args)
                if _upd_to_sparse_27474[]
                    _upd_to_sparse_27474 = glam_release!(_upd_to_sparse_27474, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_27459, 0), finch_size(_upd_alt_27459, 1), ))
                    (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_use_dense_27464, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3827a358496d4b8c9e87cab80fe3beb5(_upd_alt_27459, _W_alt_27443, _W_in_dense_27446, _upd_use_dense_27464, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_27459, 0), finch_size(_upd_alt_27459, 1))
                else
                    _upd_to_sparse_27474 = glam_release!(_upd_to_sparse_27474, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_27225, 0), finch_size(_H_slice_27225, 1), ))
                (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_use_dense_27464, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_cd1059ea689a4c22805dad92897dee80(_H_slice_27225, G, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_use_dense_27464, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_27225, 0), finch_size(_H_slice_27225, 1), finch_size(G, 1))
                _H_slice_27225 = glam_release!(_H_slice_27225, glam_args)
            end
            _upd_in_dense_27462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_in_dense_27462, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e7a2ab18436445beae53a372114a9390(_upd_use_dense_27464, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27462)
            _upd_use_dense_27464 = glam_release!(_upd_use_dense_27464, glam_args)
        else
            _W_use_dense_27448 = glam_release!(_W_use_dense_27448, glam_args)
            __upd_alt_27459_size_27476 = glam_size(_upd_alt_27459, 0)
            __upd_alt_27459_size_27477 = glam_size(_upd_alt_27459, 1)
            __H_slice_27225_stored_27478 = glam_dimension_size(_H_slice_27225, 0)
            __H_slice_27225_stored_27479 = glam_dimension_size(_H_slice_27225, 1)
            _upd_est_27480 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_27475 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_27225, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_use_dense_27475, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_12b6902d424c48bdaa127c6930451af1(__H_slice_27225_stored_27478, __H_slice_27225_stored_27479, __upd_alt_27459_size_27476, __upd_alt_27459_size_27477, _H_slice_27225, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_27480, _upd_use_dense_27475)
            __H_slice_27225_stored_27478 = glam_release!(__H_slice_27225_stored_27478, glam_args)
            __H_slice_27225_stored_27479 = glam_release!(__H_slice_27225_stored_27479, glam_args)
            __upd_alt_27459_size_27476 = glam_release!(__upd_alt_27459_size_27476, glam_args)
            __upd_alt_27459_size_27477 = glam_release!(__upd_alt_27459_size_27477, glam_args)
            _upd_est_27480 = glam_release!(_upd_est_27480, glam_args)
            if _upd_use_dense_27475[]
                _upd_alt_27459 = glam_release!(_upd_alt_27459, glam_args)
                _upd_alt_27459 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_27225, 0), finch_size(_H_slice_27225, 1), ))
                __upd_alt_27459_nnz_count_27463 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_27459_nnz_count_27463_local_36588 = Finch.Scalar{0, Int64}(0)
                (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_27459_nnz_count_27463, ) = kernel_d0c44f02e08c4709b05314ecd24585e7(_H_slice_27225, G, W, _W_alt_27443, _W_in_dense_27446, H, bc_update, d, nS0, paths, upd, _upd_alt_27459, __upd_alt_27459_nnz_count_27463, ___upd_alt_27459_nnz_count_27463_local_36588, finch_size(_H_slice_27225, 0), finch_size(_H_slice_27225, 1), finch_size(G, 1))
                ___upd_alt_27459_nnz_count_27463_local_36588 = glam_release!(___upd_alt_27459_nnz_count_27463_local_36588, glam_args)
                _H_slice_27225 = glam_release!(_H_slice_27225, glam_args)
                _upd_use_dense_27475 = glam_release!(_upd_use_dense_27475, glam_args)
                __upd_alt_27459_stored_27481 = glam_nnz(_upd_alt_27459, __upd_alt_27459_nnz_count_27463, 0)
                __upd_alt_27459_stored_27482 = glam_nnz(_upd_alt_27459, __upd_alt_27459_nnz_count_27463, 1)
                __upd_alt_27459_nnz_count_27463 = glam_release!(__upd_alt_27459_nnz_count_27463, glam_args)
                __upd_alt_27459_size_27483 = glam_size(_upd_alt_27459, 0)
                __upd_alt_27459_size_27484 = glam_size(_upd_alt_27459, 1)
                _upd_use_dense_27475 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_27485 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_to_sparse_27485, _upd_use_dense_27475, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_73e2d598754f4428aa2c08d5b816dc1f(__upd_alt_27459_stored_27481, __upd_alt_27459_stored_27482, __upd_alt_27459_size_27483, __upd_alt_27459_size_27484, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_27475, _upd_to_sparse_27485)
                __upd_alt_27459_size_27483 = glam_release!(__upd_alt_27459_size_27483, glam_args)
                __upd_alt_27459_size_27484 = glam_release!(__upd_alt_27459_size_27484, glam_args)
                __upd_alt_27459_stored_27481 = glam_release!(__upd_alt_27459_stored_27481, glam_args)
                __upd_alt_27459_stored_27482 = glam_release!(__upd_alt_27459_stored_27482, glam_args)
                if _upd_to_sparse_27485[]
                    _upd_to_sparse_27485 = glam_release!(_upd_to_sparse_27485, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_27459, 0), finch_size(_upd_alt_27459, 1), ))
                    (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_use_dense_27475, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_3827a358496d4b8c9e87cab80fe3beb5(_upd_alt_27459, _W_alt_27443, _W_in_dense_27446, _upd_use_dense_27475, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_27459, 0), finch_size(_upd_alt_27459, 1))
                else
                    _upd_to_sparse_27485 = glam_release!(_upd_to_sparse_27485, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_27225, 0), finch_size(_H_slice_27225, 1), ))
                (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_use_dense_27475, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e91eab5159624499a9524507e4d88de0(_H_slice_27225, G, W, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_use_dense_27475, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_27225, 0), finch_size(_H_slice_27225, 1), finch_size(G, 1))
                _H_slice_27225 = glam_release!(_H_slice_27225, glam_args)
            end
            _upd_in_dense_27462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_in_dense_27462, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e7a2ab18436445beae53a372114a9390(_upd_use_dense_27475, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27462)
            _upd_use_dense_27475 = glam_release!(_upd_use_dense_27475, glam_args)
        end
        if _upd_in_dense_27462[]
            (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_in_dense_27462, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1139d01bfd6f4469b6322d8fd73c162b(bc_update, _upd_alt_27459, paths, _W_alt_27443, _W_in_dense_27446, _upd_in_dense_27462, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_in_dense_27462, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6e16dfa9715c42a992fa257a7091705b(bc_update, upd, paths, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_in_dense_27462, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_27233 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_27236 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_27443, _W_in_dense_27446, _condition_27236, _upd_alt_27459, _upd_in_dense_27462, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_75e01f9046174109b97a74ef1e46a198(d, _W_alt_27443, _W_in_dense_27446, _upd_alt_27459, _upd_in_dense_27462, G, H, W, bc_update, nS0, paths, upd, _d_27233, _condition_27236)
    end
    _condition_27236 = glam_release!(_condition_27236, glam_args)
    _W_alt_27443 = glam_release!(_W_alt_27443, glam_args)
    _upd_alt_27459 = glam_release!(_upd_alt_27459, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_27446[]
        _W_in_dense_27446 = glam_release!(_W_in_dense_27446, glam_args)
    else
        _W_in_dense_27446 = glam_release!(_W_in_dense_27446, glam_args)
    end
    if _upd_in_dense_27462[]
        _upd_in_dense_27462 = glam_release!(_upd_in_dense_27462, glam_args)
    else
        _upd_in_dense_27462 = glam_release!(_upd_in_dense_27462, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_27231 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_36922 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_013bf9f15d9e4db499ccbfb560754d5a(bc_update, nS0, centrality, _centrality_27231, _nS0_local_36922, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_36922 = glam_release!(_nS0_local_36922, glam_args)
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
