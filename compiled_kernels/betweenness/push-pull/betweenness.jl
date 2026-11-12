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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#26900 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#26900_local#27163 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#26900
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
    Finch.@finch_kernel function kernel_2aacfdcce4514b62bbd263ace64c87f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v18,v19)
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
# arguments: ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#26883 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, #G_T#26867, #G_stored#26872, #frontier#26856, #frontier_alt#26880, #frontier_in_dense#26883, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3b20cd6fd69140308ea1f4acd479141e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := false
        return v0,v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 2
# arguments: ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#26883 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, #G_T#26867, #G_stored#26872, #frontier#26856, #frontier_alt#26880, #frontier_in_dense#26883, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3da3b088c5904a98a7a271936e6a6a53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18[] := true
        return v0,v1,v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 3
# arguments: ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#26883 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #frontier#26856, #frontier_alt#26880, #frontier_in_dense#26883, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cddb9218a9914155860b606c0cf3c21d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20[] := false
        return v0,v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#26883 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_in_dense#26883, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_85c2bbef8a0241b6858ca73b828eda72(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0,v22,v23,v24,v25,v26
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#26863 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#26863_local#27521 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d3e3dbe3d69b4ee58af5c086c7c5219e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#26904 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26905 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#26902 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26903 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#26906 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_2ab52fb4bedd465b8ab3a22be59173fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := min((v0[] * v1[]),(v2[] * v3[]))
        v30[] := (v29[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#26900 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#27782 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#27782_local#27868 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#26900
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
    Finch.@finch_kernel function kernel_18d85521358d4aec9e7dbb803776b8c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#26907 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26908 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#26909 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26910 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#26911 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_to_sparse#26911, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_30fb64eecf8f44ed83ee9ac8baf76ce2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
        v29[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v30 .= false
        v30[] <<Finch.initwrite(false)>>= !(v29[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v30,v29,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_cf84dbeba18b41dda266096deb8d44b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8f1bbc0406864179ba405fd430c52abd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#26896_stored#26914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#26896_stored#26915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#26912 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26913 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#26916 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ab52fb4bedd465b8ab3a22be59173fa

# block kernel 12
# arguments: #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#26900 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#26900_local#28292 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#26900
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
    Finch.@finch_kernel function kernel_d2e905a127d146019f2108a3ebda6da5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#26917 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26918 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#26919 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26920 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#26921 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_to_sparse#26921, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_30fb64eecf8f44ed83ee9ac8baf76ce2

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_cf84dbeba18b41dda266096deb8d44b4

# block kernel 15
# arguments: #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_dfa1776b5a9a4a0eaee315861ba83191(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v0,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#26901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, #unvisited_use_dense#26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_d8f323bd70254705a39e52b1fdb753e1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v26,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 17
# arguments: #frontier_stored#26868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#26870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#26871 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_size#26874 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#26876 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#26877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #push_pull_condition#26879, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a765737acc174c54aa00d0f1c366f2ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v33[] := ((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1))
        v34[] := ((max(min(v0[],v1[]),1) * max(min(v6[],v5[]),1)) * max(min(min(v2[],v7[]),(v8[] / max(max(v2[],v7[]),1))),1))
        v35[] := (v33[] <= v34[])
        return v7,v9,v10,v11,v12,v13,v14,v4,v15,v16,v17,v18,v19,v20,v35,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 18
# arguments: ##frontier_alt#26880_size#26952 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#26953 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_size#26954 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#26955 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26957 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#26950 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#26951 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_est#26958 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#26949 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26949, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1a266195072e494292a57afb1d7abda9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v4,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 19
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26856_alt#26944_nnz_count#26948 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#26856_alt#26944_nnz_count#26948_local#28828 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26856_alt#26944_nnz_count#26948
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
    Finch.@finch_kernel function kernel_f422f2608e9347df82ca05be020962f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#26856_alt#26944_stored#26959 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_stored#26960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#26961 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#26962 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#26949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_to_sparse#26963 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_to_sparse#26963, ##frontier#26856_use_dense#26949, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
        v30[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v31 .= false
        v31[] <<Finch.initwrite(false)>>= !(v30[])
        return v4,v5,v6,v7,v8,v9,v31,v30,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29
    end
end)

# block kernel 21
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#26949 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26949, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_a9d46d6e803d4e188b2227cf66cbcb39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#26949 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26949, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ba17306394134e9796a6065b1588c212(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#26856_use_dense#26949 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c9887afdb8ef4c5088324474550237bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v27 .= false
        v27[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v27,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26
    end
end)

# block kernel 24
# arguments: ##frontier_alt#26880_size#26967 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#26968 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_size#26969 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#26970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_size#26971 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#26965 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#26966 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_est#26973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#26964 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26964, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_f48b62a9cae94385bee686286deb1de7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v5,v9,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 25
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26856_alt#26944_nnz_count#26948 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#29269 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#26856_alt#26944_nnz_count#26948_local#29356 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26856_alt#26944_nnz_count#26948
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
    Finch.@finch_kernel function kernel_f4f47a88d8084ca1976e4a9ff800c4a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#26856_alt#26944_stored#26974 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_stored#26975 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#26976 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#26977 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#26964 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_to_sparse#26978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_to_sparse#26978, ##frontier#26856_use_dense#26964, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ba81f3db50c74d3ca1e8435ea9bc2a15

# block kernel 27
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#26964 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26964, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a9d46d6e803d4e188b2227cf66cbcb39

# block kernel 28
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#26964 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#29359 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26964, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_0630c71a829b489f97c3c6f3648c9848(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#26856_use_dense#26964 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c9887afdb8ef4c5088324474550237bf

# block kernel 30
# arguments: #frontier_stored#26868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#26870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#26871 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_size#26874 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#26876 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#26877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #push_pull_condition#26879, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a765737acc174c54aa00d0f1c366f2ea

# block kernel 31
# arguments: ##frontier_alt#26880_size#26982 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#26896_size#26983 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#26880_size#26984 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#26985 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#26896_stored#26987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#26980 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#26981 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_est#26988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#26979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26979, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_206462ef8b954ba2af9cfb1ea1e0a858(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v4,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 32
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26856_alt#26944_nnz_count#26948 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#26856_alt#26944_nnz_count#26948_local#29985 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26856_alt#26944_nnz_count#26948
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
    Finch.@finch_kernel function kernel_4947504bdca344c19a33b639a3359847(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#26856_alt#26944_stored#26989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_stored#26990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#26991 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#26992 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#26979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_to_sparse#26993 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_to_sparse#26993, ##frontier#26856_use_dense#26979, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ba81f3db50c74d3ca1e8435ea9bc2a15

# block kernel 34
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#26979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26979, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a9d46d6e803d4e188b2227cf66cbcb39

# block kernel 35
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#26979 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26979, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_9027dd60b4c34c6d891df6fab3dfa30d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#26856_use_dense#26979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c9887afdb8ef4c5088324474550237bf

# block kernel 37
# arguments: ##frontier_alt#26880_size#26997 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#26896_size#26998 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_size#26999 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#26896_stored#27000 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_size#27001 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#26995 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#26996 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_est#27003 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#26994 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26994, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_260b7970bcb84e55922ea75cd2dbd64d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v4[] / max(max(v4[],v5[]),1))),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v5,v10,v11,v12,v34,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 38
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26856_alt#26944_nnz_count#26948 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#30426 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#26856_alt#26944_nnz_count#26948_local#30513 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26856_alt#26944_nnz_count#26948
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
    Finch.@finch_kernel function kernel_82964bb8304542dbbd780c6d416cb1f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#26856_alt#26944_stored#27004 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_stored#27005 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#27006 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27007 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#26994 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_to_sparse#27008 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_to_sparse#27008, ##frontier#26856_use_dense#26994, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ba81f3db50c74d3ca1e8435ea9bc2a15

# block kernel 40
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#26994 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26994, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a9d46d6e803d4e188b2227cf66cbcb39

# block kernel 41
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#26994 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#30516 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#26994, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_500f7c1aff4341f795150ac2dd2b0ec8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#26856_use_dense#26994 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c9887afdb8ef4c5088324474550237bf

# block kernel 43
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#26863 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#26863_local#27609 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_715553fe4f9d426fbec9282dc2e87581(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#26925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#26923 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26924 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#26927 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ab52fb4bedd465b8ab3a22be59173fa

# block kernel 45
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#26900 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#31030 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#31030_local#31116 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#26900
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
    Finch.@finch_kernel function kernel_8ada0d76edef4167ac27f3adc8dc54f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #unvisited_stored#26928 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26929 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#26930 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26931 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#26932 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_to_sparse#26932, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_30fb64eecf8f44ed83ee9ac8baf76ce2

# block kernel 47
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_cf84dbeba18b41dda266096deb8d44b4

# block kernel 48
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_7999ecbb99b343a3a25bb21cd0f94ced(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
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
# arguments: ##unvisited_alt#26896_stored#26935 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#26896_stored#26936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#26933 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26934 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#26937 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2ab52fb4bedd465b8ab3a22be59173fa

# block kernel 50
# arguments: #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#26900 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#26900_local#31540 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#26900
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
    Finch.@finch_kernel function kernel_97b43ebd57e84d96921bbfae8504be5b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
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
# arguments: #unvisited_stored#26938 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26939 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#26940 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#26941 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#26942 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_to_sparse#26942, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_30fb64eecf8f44ed83ee9ac8baf76ce2

# block kernel 52
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_cf84dbeba18b41dda266096deb8d44b4

# block kernel 53
# arguments: #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_4acf9e2e73bd40169d42bbcf7ef77497(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        for v53 = 1:v26
            for v54 = 1:v27
                v0[v54,v53] &= isequal(v1[v54,v53],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v18,v19,v20,v21,v1,v22,v23,v24,v25
    end
end)

# block kernel 54
# arguments: #unvisited_use_dense#26922 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, #unvisited_use_dense#26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d8f323bd70254705a39e52b1fdb753e1

# block kernel 55
# arguments: #frontier_stored#26868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#26870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#26871 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_size#26874 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#26876 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#26877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #push_pull_condition#26879, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a765737acc174c54aa00d0f1c366f2ea

# block kernel 56
# arguments: #frontier_stored#27012 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27013 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27014 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27015 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27017 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#27010 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27011 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_est#27018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#27009 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27009, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_3139dec6f02a410b9c5f8cde51cbddb4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v4,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 57
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26856_alt#26944_nnz_count#26948 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#26856_alt#26944_nnz_count#26948_local#32076 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26856_alt#26944_nnz_count#26948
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
    Finch.@finch_kernel function kernel_0c4ff85ffda842e5b45385d304389c99(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#26856_alt#26944_stored#27019 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_stored#27020 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#27021 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27022 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#27009 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_to_sparse#27023 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_to_sparse#27023, ##frontier#26856_use_dense#27009, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ba81f3db50c74d3ca1e8435ea9bc2a15

# block kernel 59
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#27009 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27009, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a9d46d6e803d4e188b2227cf66cbcb39

# block kernel 60
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#27009 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27009, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8ab7d5fda77640d498c1db6d5ab9bcf0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#26856_use_dense#27009 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c9887afdb8ef4c5088324474550237bf

# block kernel 62
# arguments: #frontier_stored#27027 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#27028 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_size#27029 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#27030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27031 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27033 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27025 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27026 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_est#27034 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#27024 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27024, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_052f5e91690f477c852ca3b86de6d14f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v5,v12,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 63
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26856_alt#26944_nnz_count#26948 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#32519 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#26856_alt#26944_nnz_count#26948_local#32606 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26856_alt#26944_nnz_count#26948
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
    Finch.@finch_kernel function kernel_bea48f12a1e64f50ba6b25cf50f26922(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#26856_alt#26944_stored#27035 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_stored#27036 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#27037 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27038 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#27024 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_to_sparse#27039 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_to_sparse#27039, ##frontier#26856_use_dense#27024, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ba81f3db50c74d3ca1e8435ea9bc2a15

# block kernel 65
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#27024 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27024, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a9d46d6e803d4e188b2227cf66cbcb39

# block kernel 66
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#27024 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#32609 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27024, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b90a2897fa9d4d52a56008d6d3114ec3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#26856_use_dense#27024 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c9887afdb8ef4c5088324474550237bf

# block kernel 68
# arguments: #frontier_stored#26868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26869 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#26870 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#26871 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#26873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_size#26874 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#26876 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #push_pull_cost#26877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_cost#26878 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #push_pull_condition#26879 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #push_pull_condition#26879, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a765737acc174c54aa00d0f1c366f2ea

# block kernel 69
# arguments: #frontier_stored#27043 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#26896_size#27044 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#27045 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#27046 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#26896_stored#27048 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#27041 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27042 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_est#27049 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#27040 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27040, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_099c7d77d11249f38da52456f7ddeda6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34)
        v33[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v34[] := (v33[] > (0.04 * (v6[] * v7[])))
        return v8,v9,v10,v11,v12,v13,v34,v14,v15,v16,v17,v18,v4,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32
    end
end)

# block kernel 70
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26856_alt#26944_nnz_count#26948 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#26856_alt#26944_nnz_count#26948_local#33235 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26856_alt#26944_nnz_count#26948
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
    Finch.@finch_kernel function kernel_0ab7a442aeea44d5a87f286b9098bbf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v31)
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
# arguments: ###frontier#26856_alt#26944_stored#27050 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_stored#27051 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#27052 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27053 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#27040 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_to_sparse#27054 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_to_sparse#27054, ##frontier#26856_use_dense#27040, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ba81f3db50c74d3ca1e8435ea9bc2a15

# block kernel 72
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#27040 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27040, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a9d46d6e803d4e188b2227cf66cbcb39

# block kernel 73
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#27040 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27040, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8994c9ca82234c32b373b7f1b7f2792c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v30)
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
# arguments: ##frontier#26856_use_dense#27040 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c9887afdb8ef4c5088324474550237bf

# block kernel 75
# arguments: #frontier_stored#27058 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#26896_size#27059 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_size#27060 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#26896_stored#27061 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#27062 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_size#27064 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27056 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27057 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_est#27065 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#27055 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27055, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_891f280484a545839e9c13cfe8f6ac1d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33,v34,v35)
        v34[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(min(v4[],v5[]),(v6[] / max(max(v4[],v5[]),1))),1)),(v7[] * v8[]))
        v35[] := (v34[] > (0.04 * (v7[] * v8[])))
        return v9,v10,v11,v12,v5,v13,v35,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32,v33
    end
end)

# block kernel 76
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#26856_alt#26944_nnz_count#26948 :: FiberTensorFType(ElementLevelFType(fv=0)), #short_circuit#33678 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ####frontier#26856_alt#26944_nnz_count#26948_local#33765 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#26856_alt#26944_nnz_count#26948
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
    Finch.@finch_kernel function kernel_a7a67b7a80434ab8a9a20e65d1c32832(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: ###frontier#26856_alt#26944_stored#27066 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_stored#27067 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#26856_alt#26944_size#27068 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#26856_alt#26944_size#27069 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#27055 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_to_sparse#27070 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_to_sparse#27070, ##frontier#26856_use_dense#27055, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ba81f3db50c74d3ca1e8435ea9bc2a15

# block kernel 78
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_use_dense#27055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27055, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a9d46d6e803d4e188b2227cf66cbcb39

# block kernel 79
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_use_dense#27055 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #short_circuit#33768 :: ShortCircuitScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_use_dense#27055, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_1bf99ade9159479ca1872969112bfba7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier#26856_use_dense#27055 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_c9887afdb8ef4c5088324474550237bf

# block kernel 81
# arguments: ##frontier#26856_stored#26888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_stored#26889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_size#26886 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#26880_size#26887 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#26890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b43f7a676b174fabadc405bfc055c6be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v32[] := (v31[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 82
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#26880_nnz_count#26884 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#26880_nnz_count#26884_local#34375 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#26880_nnz_count#26884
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
    Finch.@finch_kernel function kernel_593eb5f41a0f484ebb29bcf4acb2e62a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#26880_stored#26891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_stored#26892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_size#26893 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#26880_size#26894 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#26895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_to_sparse#26895, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_ad4ab918520d41a49841333d522c07a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32)
        v31[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v32 .= false
        v32[] <<Finch.initwrite(false)>>= !(v31[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v32,v31,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30
    end
end)

# block kernel 84
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_8578d07014464fef994edc6ca04e869f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_8578d07014464fef994edc6ca04e869f

# block kernel 86
# arguments: ##frontier#26856_stored#26888 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_stored#26889 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_size#26886 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#26880_size#26887 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#26890 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_b43f7a676b174fabadc405bfc055c6be

# block kernel 87
# arguments: #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#26880_nnz_count#26884 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#26880_nnz_count#26884_local#34819 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#26880_nnz_count#26884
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
    Finch.@finch_kernel function kernel_4f197a9814a44ca18835d48bf07c8912(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30)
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
# arguments: ##frontier_alt#26880_stored#26891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_stored#26892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#26880_size#26893 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#26880_size#26894 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#26895 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_to_sparse#26895, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_ad4ab918520d41a49841333d522c07a2

# block kernel 89
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_600a2bc8707047a9840ced2a403e7f58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_748442a87fae4f41906d97d941e8ac59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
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
# arguments: #frontier_use_dense#26885 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#26883 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_in_dense#26883, #frontier_use_dense#26885, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_92d936217a6a4516b7b856b4a05cf3f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v28 .= false
        v28[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v28,v0,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27
    end
end)

# block kernel 92
# arguments: #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#26883 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35172 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_in_dense#26883, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_c9eab7dd8bb44959a07dfccc75fecd14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##G_T#26867_stored#26875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#26972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27002 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27032 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_T#26867_stored#27063 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#26856_alt#26944 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_T#26867 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #G_stored#26872 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26956 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#26986 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27016 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#27047 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#26856 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#26880 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#26883 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#26896 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35262 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##G_T#26867_stored#26875, ##G_T#26867_stored#26972, ##G_T#26867_stored#27002, ##G_T#26867_stored#27032, ##G_T#26867_stored#27063, ##frontier#26856_alt#26944, ##frontier#26856_in_dense#26947, #G_T#26867, #G_stored#26872, #G_stored#26956, #G_stored#26986, #G_stored#27016, #G_stored#27047, #frontier#26856, #frontier_alt#26880, #frontier_in_dense#26883, #unvisited_alt#26896, #unvisited_in_dense#26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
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
    Finch.@finch_kernel function kernel_b6165073cccc42a8b244779ddd9fde7e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31)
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
# arguments: #unvisited_in_dense#26899 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#26856_in_dense#26947 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#26943 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#26856_in_dense#26947, #unvisited_in_alt#26943, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_1ada8f94e09a485fa6acfebb1cb6cb82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 95
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#26864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#26864, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a76ac3b671e74a728be75af14b4d8c02(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#26864 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27071, #W_in_dense#27074, #condition#26864, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_df8c7878cdb14264b50eaca104417022(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10[] := false
        return v0,v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 97
# arguments: #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#26864 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27090 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27071, #W_in_dense#27074, #condition#26864, #upd_alt#27087, #upd_in_dense#27090, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_6cb4ff19f67c4b4caf650b972e9c35c4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := false
        return v0,v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 98
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26850 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#26851 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26852 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#26865 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#26865_local#35462 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#26851, #H_size#26852, #H_slice#26850, #W_alt#27071, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_322c6cdc0e314c358f652feb24dbcbaf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#26850_stored#27079 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#26850_stored#27080 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27071_size#27077 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#27071_size#27078 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26851 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26852 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26850 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#27081 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#27076 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#26851, #H_size#26852, #H_slice#26850, #W_alt#27071, #W_use_dense#27076, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_8b224c916b0241abb920c0f01f93904b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: #H_slice#26850 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#26851 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26852 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#27071_nnz_count#27075 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#27071_nnz_count#27075_local#35571 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#26851, #H_size#26852, #W_alt#27071, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#27071_nnz_count#27075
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
    Finch.@finch_kernel function kernel_e1ab8425d6a24decaed7b5302152cdc3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##W_alt#27071_stored#27082 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27071_stored#27083 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#27071_size#27084 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#27071_size#27085 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26851 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26852 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#27076 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#27086 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#26851, #H_size#26852, #W_alt#27071, #W_to_sparse#27086, #W_use_dense#27076, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_06527819e76441d5851e167bdd6be190(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 102
# arguments: #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#26851 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26852 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#27076 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#26851, #H_size#26852, #W_alt#27071, #W_use_dense#27076, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_894abe43bc3f4809ae30af710ab69eea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #H_slice#26850 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#26851 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26852 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#27076 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#26851, #H_size#26852, #W_alt#27071, #W_use_dense#27076, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_f100664fcda248049a53082fd24660ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: #W_use_dense#27076 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#26851 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#26852 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#26851, #H_size#26852, #W_alt#27071, #W_in_dense#27074, #W_use_dense#27076, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_fb27f0d29c084c7dab6c3faf332a6554(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 105
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26853 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#27076 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#26866 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#26866_local#35815 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#26853, #W_alt#27071, #W_in_dense#27074, #W_use_dense#27076, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_4e1b899ad2324c19a4f451a978b992e6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18,v19)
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
# arguments: ##H_slice#26853_stored#27095 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#26853_stored#27096 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27087_size#27093 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27087_size#27094 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26853 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#27097 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#27092 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#26853, #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_use_dense#27092, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_fb85961553d142eba7215427bc9539e8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v17,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 107
# arguments: #H_slice#26853 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#27087_nnz_count#27091 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#27087_nnz_count#27091_local#35923 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#27087_nnz_count#27091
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
    Finch.@finch_kernel function kernel_600b4a3ac6fb4c54b9ea588e2ac7d8f1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#27087_stored#27098 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27087_stored#27099 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27087_size#27100 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27087_size#27101 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27092 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#27102 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_to_sparse#27102, #upd_use_dense#27092, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_acdc70d584e24667becdc796e57b69ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v6,v16,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 109
# arguments: #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#27092 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_use_dense#27092, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_a401cbd015dd46daab7616476d78a1fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #H_slice#26853 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27092 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_use_dense#27092, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_263cc17d978143dea67622d337940043(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#27092 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27090 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_in_dense#27090, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_c0453a325d8f41e9bdda7938922f6d52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v12,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 112
# arguments: ##H_slice#26853_stored#27106 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#26853_stored#27107 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27087_size#27104 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27087_size#27105 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#26853 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#27108 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#27103 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#26853, #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_use_dense#27103, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_fb85961553d142eba7215427bc9539e8

# block kernel 113
# arguments: #H_slice#26853 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#27087_nnz_count#27091 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#27087_nnz_count#27091_local#36216 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#27087_nnz_count#27091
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
    Finch.@finch_kernel function kernel_d7db388512dd42a7bdb70013c08c7f41(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##upd_alt#27087_stored#27109 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27087_stored#27110 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#27087_size#27111 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#27087_size#27112 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27103 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#27113 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_to_sparse#27113, #upd_use_dense#27103, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_acdc70d584e24667becdc796e57b69ba

# block kernel 115
# arguments: #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#27103 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_use_dense#27103, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_a401cbd015dd46daab7616476d78a1fc

# block kernel 116
# arguments: #H_slice#26853 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#27103 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_use_dense#27103, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_466eac7156f347dfa379de5279ecf948(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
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
# arguments: #upd_use_dense#27103 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27090 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_in_dense#27090, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_c0453a325d8f41e9bdda7938922f6d52

# block kernel 118
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#27090 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_in_dense#27090, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_b67cc600af24415f8540c553ee83bdef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v1,v5,v6,v7,v8,v0,v9,v10,v2,v11
    end
end)

# block kernel 119
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27090 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#27071, #W_in_dense#27074, #upd_alt#27087, #upd_in_dense#27090, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_54ebcd9793304a6fbafade0339ea10bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        for v29 = 1:v12
            for v30 = 1:v13
                v0[v30,v29] += (v1[v30,v29] * v2[v30,v29])
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v2,v1
    end
end)

# block kernel 120
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#27071 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#27074 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#27087 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#27090 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#26861 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#26864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#27071, #W_in_dense#27074, #condition#26864, #upd_alt#27087, #upd_in_dense#27090, G, H, W, bc_update, d, nS0, paths, upd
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
    Finch.@finch_kernel function kernel_01a288696ea14a949c2b83d9f0cb7bce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] - 1)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v12[] > 2)
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v12,v9,v10,v11
    end
end)

# block kernel 121
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#26859 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#36550 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: centrality
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_87b228e2183544c081fa254db67a7d5f(v0,v1,v2,v3,v4,v5,v6)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_26900, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_26900_local_27163, _init_arg_26857, _init_arg_26858, _frontier_26856, _G_T_26867, _G_stored_26872, __G_T_26867_stored_26875, _init_arg_26881, _init_arg_26882, _frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, _frontier_in_dense_26883, _init_arg_26897, _init_arg_26898, _unvisited_alt_26896, _unvisited_in_dense_26899, _init_arg_26945, _init_arg_26946, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, __frontier_26856_in_dense_26947, _G_stored_26956, __G_T_26867_stored_26972, _G_stored_26986, __G_T_26867_stored_27002, _G_stored_27016, __G_T_26867_stored_27032, _G_stored_27047, __G_T_26867_stored_27063, _init_arg_26863, __init_arg_26863_local_27521, _unvisited_size_26902, _unvisited_size_26903, _unvisited_stored_26904, _unvisited_stored_26905, _unvisited_est_26906, _unvisited_use_dense_26901, _unvisited_nnz_delta_27782, __unvisited_nnz_delta_27782_local_27868, _unvisited_stored_26907, _unvisited_stored_26908, _unvisited_size_26909, _unvisited_size_26910, _unvisited_to_sparse_26911, _unvisited_size_26912, _unvisited_size_26913, __unvisited_alt_26896_stored_26914, __unvisited_alt_26896_stored_26915, _unvisited_est_26916, __unvisited_nnz_count_26900_local_28292, _unvisited_stored_26917, _unvisited_stored_26918, _unvisited_size_26919, _unvisited_size_26920, _unvisited_to_sparse_26921, _frontier_stored_26868, _unvisited_stored_26869, _frontier_stored_26870, _G_size_26871, _unvisited_stored_26873, __G_T_26867_size_26874, _frontier_size_26876, _push_pull_cost_26877, _push_pull_cost_26878, _push_pull_condition_26879, ___frontier_26856_alt_26944_size_26950, ___frontier_26856_alt_26944_size_26951, __frontier_alt_26880_size_26952, _unvisited_stored_26953, __frontier_alt_26880_size_26954, _G_size_26955, _unvisited_stored_26957, __frontier_26856_est_26958, __frontier_26856_use_dense_26949, ____frontier_26856_alt_26944_nnz_count_26948_local_28828, ___frontier_26856_alt_26944_stored_26959, ___frontier_26856_alt_26944_stored_26960, ___frontier_26856_alt_26944_size_26961, ___frontier_26856_alt_26944_size_26962, __frontier_26856_to_sparse_26963, ___frontier_26856_alt_26944_size_26965, ___frontier_26856_alt_26944_size_26966, __frontier_alt_26880_size_26967, _unvisited_stored_26968, __G_T_26867_size_26969, _unvisited_stored_26970, __frontier_alt_26880_size_26971, __frontier_26856_est_26973, __frontier_26856_use_dense_26964, _short_circuit_29269, ____frontier_26856_alt_26944_nnz_count_26948_local_29356, ___frontier_26856_alt_26944_stored_26974, ___frontier_26856_alt_26944_stored_26975, ___frontier_26856_alt_26944_size_26976, ___frontier_26856_alt_26944_size_26977, __frontier_26856_to_sparse_26978, _short_circuit_29359, ___frontier_26856_alt_26944_size_26980, ___frontier_26856_alt_26944_size_26981, __frontier_alt_26880_size_26982, __unvisited_alt_26896_size_26983, __frontier_alt_26880_size_26984, _G_size_26985, __unvisited_alt_26896_stored_26987, __frontier_26856_est_26988, __frontier_26856_use_dense_26979, ____frontier_26856_alt_26944_nnz_count_26948_local_29985, ___frontier_26856_alt_26944_stored_26989, ___frontier_26856_alt_26944_stored_26990, ___frontier_26856_alt_26944_size_26991, ___frontier_26856_alt_26944_size_26992, __frontier_26856_to_sparse_26993, ___frontier_26856_alt_26944_size_26995, ___frontier_26856_alt_26944_size_26996, __frontier_alt_26880_size_26997, __unvisited_alt_26896_size_26998, __G_T_26867_size_26999, __unvisited_alt_26896_stored_27000, __frontier_alt_26880_size_27001, __frontier_26856_est_27003, __frontier_26856_use_dense_26994, _short_circuit_30426, ____frontier_26856_alt_26944_nnz_count_26948_local_30513, ___frontier_26856_alt_26944_stored_27004, ___frontier_26856_alt_26944_stored_27005, ___frontier_26856_alt_26944_size_27006, ___frontier_26856_alt_26944_size_27007, __frontier_26856_to_sparse_27008, _short_circuit_30516, __init_arg_26863_local_27609, _unvisited_size_26923, _unvisited_size_26924, _unvisited_stored_26925, _unvisited_stored_26926, _unvisited_est_26927, _unvisited_use_dense_26922, _unvisited_nnz_delta_31030, __unvisited_nnz_delta_31030_local_31116, _unvisited_stored_26928, _unvisited_stored_26929, _unvisited_size_26930, _unvisited_size_26931, _unvisited_to_sparse_26932, _unvisited_size_26933, _unvisited_size_26934, __unvisited_alt_26896_stored_26935, __unvisited_alt_26896_stored_26936, _unvisited_est_26937, __unvisited_nnz_count_26900_local_31540, _unvisited_stored_26938, _unvisited_stored_26939, _unvisited_size_26940, _unvisited_size_26941, _unvisited_to_sparse_26942, ___frontier_26856_alt_26944_size_27010, ___frontier_26856_alt_26944_size_27011, _frontier_stored_27012, _unvisited_stored_27013, _frontier_stored_27014, _G_size_27015, _unvisited_stored_27017, __frontier_26856_est_27018, __frontier_26856_use_dense_27009, ____frontier_26856_alt_26944_nnz_count_26948_local_32076, ___frontier_26856_alt_26944_stored_27019, ___frontier_26856_alt_26944_stored_27020, ___frontier_26856_alt_26944_size_27021, ___frontier_26856_alt_26944_size_27022, __frontier_26856_to_sparse_27023, ___frontier_26856_alt_26944_size_27025, ___frontier_26856_alt_26944_size_27026, _frontier_stored_27027, _unvisited_stored_27028, __G_T_26867_size_27029, _unvisited_stored_27030, _frontier_stored_27031, _frontier_size_27033, __frontier_26856_est_27034, __frontier_26856_use_dense_27024, _short_circuit_32519, ____frontier_26856_alt_26944_nnz_count_26948_local_32606, ___frontier_26856_alt_26944_stored_27035, ___frontier_26856_alt_26944_stored_27036, ___frontier_26856_alt_26944_size_27037, ___frontier_26856_alt_26944_size_27038, __frontier_26856_to_sparse_27039, _short_circuit_32609, ___frontier_26856_alt_26944_size_27041, ___frontier_26856_alt_26944_size_27042, _frontier_stored_27043, __unvisited_alt_26896_size_27044, _frontier_stored_27045, _G_size_27046, __unvisited_alt_26896_stored_27048, __frontier_26856_est_27049, __frontier_26856_use_dense_27040, ____frontier_26856_alt_26944_nnz_count_26948_local_33235, ___frontier_26856_alt_26944_stored_27050, ___frontier_26856_alt_26944_stored_27051, ___frontier_26856_alt_26944_size_27052, ___frontier_26856_alt_26944_size_27053, __frontier_26856_to_sparse_27054, ___frontier_26856_alt_26944_size_27056, ___frontier_26856_alt_26944_size_27057, _frontier_stored_27058, __unvisited_alt_26896_size_27059, __G_T_26867_size_27060, __unvisited_alt_26896_stored_27061, _frontier_stored_27062, _frontier_size_27064, __frontier_26856_est_27065, __frontier_26856_use_dense_27055, _short_circuit_33678, ____frontier_26856_alt_26944_nnz_count_26948_local_33765, ___frontier_26856_alt_26944_stored_27066, ___frontier_26856_alt_26944_stored_27067, ___frontier_26856_alt_26944_size_27068, ___frontier_26856_alt_26944_size_27069, __frontier_26856_to_sparse_27070, _short_circuit_33768, __frontier_alt_26880_size_26886, __frontier_alt_26880_size_26887, __frontier_26856_stored_26888, __frontier_26856_stored_26889, _frontier_est_26890, _frontier_use_dense_26885, ___frontier_alt_26880_nnz_count_26884_local_34375, __frontier_alt_26880_stored_26891, __frontier_alt_26880_stored_26892, __frontier_alt_26880_size_26893, __frontier_alt_26880_size_26894, _frontier_to_sparse_26895, ___frontier_alt_26880_nnz_count_26884_local_34819, _nonempty_local_35172, _nonempty_local_35262, _unvisited_in_alt_26943, _condition_26864, _init_arg_27072, _init_arg_27073, _W_alt_27071, __W_alt_27071_nnz_count_27075, _W_in_dense_27074, _init_arg_27088, _init_arg_27089, _upd_alt_27087, __upd_alt_27087_nnz_count_27091, _upd_in_dense_27090, _H_size_26851, _H_size_26852, _H_slice_26850, _init_arg_26865, __init_arg_26865_local_35462, __W_alt_27071_size_27077, __W_alt_27071_size_27078, __H_slice_26850_stored_27079, __H_slice_26850_stored_27080, _W_est_27081, _W_use_dense_27076, ___W_alt_27071_nnz_count_27075_local_35571, __W_alt_27071_stored_27082, __W_alt_27071_stored_27083, __W_alt_27071_size_27084, __W_alt_27071_size_27085, _W_to_sparse_27086, _H_slice_26853, _init_arg_26866, __init_arg_26866_local_35815, __upd_alt_27087_size_27093, __upd_alt_27087_size_27094, __H_slice_26853_stored_27095, __H_slice_26853_stored_27096, _upd_est_27097, _upd_use_dense_27092, ___upd_alt_27087_nnz_count_27091_local_35923, __upd_alt_27087_stored_27098, __upd_alt_27087_stored_27099, __upd_alt_27087_size_27100, __upd_alt_27087_size_27101, _upd_to_sparse_27102, __upd_alt_27087_size_27104, __upd_alt_27087_size_27105, __H_slice_26853_stored_27106, __H_slice_26853_stored_27107, _upd_est_27108, _upd_use_dense_27103, ___upd_alt_27087_nnz_count_27091_local_36216, __upd_alt_27087_stored_27109, __upd_alt_27087_stored_27110, __upd_alt_27087_size_27111, __upd_alt_27087_size_27112, _upd_to_sparse_27113, _d_26861, centrality, _centrality_26859, _nS0_local_36550
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_26900 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_26900 = glam_release!(_unvisited_nnz_count_26900, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_26900 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_26900_local_27163 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_26900, ) = kernel_2aacfdcce4514b62bbd263ace64c87f8(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_26900, __unvisited_nnz_count_26900_local_27163, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_26900_local_27163 = glam_release!(__unvisited_nnz_count_26900_local_27163, glam_args)
    _init_arg_26857 = glam_size(frontier, 0)
    _init_arg_26858 = glam_size(frontier, 1)
    _frontier_26856 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_26857[]) * Int(_init_arg_26858[]))), Int(_init_arg_26858[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26857[]) + 1)), zeros(Bool, Int(_init_arg_26857[]) * Int(_init_arg_26858[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26857[])))
    _init_arg_26857 = glam_release!(_init_arg_26857, glam_args)
    _init_arg_26858 = glam_release!(_init_arg_26858, glam_args)
    _G_T_26867 = glam_transpose(G, (1, 0,))
    _G_stored_26872 = glam_dimension_size(G, 1)
    __G_T_26867_stored_26875 = glam_dimension_size(_G_T_26867, 1)
    _init_arg_26881 = glam_size(frontier, 0)
    _init_arg_26882 = glam_size(frontier, 1)
    _frontier_alt_26880 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_26881[]) * Int(_init_arg_26882[]))), Int(_init_arg_26882[])), Int(_init_arg_26881[])))
    _init_arg_26881 = glam_release!(_init_arg_26881, glam_args)
    _init_arg_26882 = glam_release!(_init_arg_26882, glam_args)
    __frontier_alt_26880_nnz_count_26884 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _frontier_in_dense_26883 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_26867_stored_26875, _G_T_26867, _G_stored_26872, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_3b20cd6fd69140308ea1f4acd479141e(__G_T_26867_stored_26875, _G_T_26867, _G_stored_26872, _frontier_26856, _frontier_alt_26880, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_26883)
    _init_arg_26897 = glam_size(unvisited, 0)
    _init_arg_26898 = glam_size(unvisited, 1)
    _unvisited_alt_26896 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_26897[]) * Int(_init_arg_26898[]))), Int(_init_arg_26898[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_26897[]) + 1)), zeros(Bool, Int(_init_arg_26897[]) * Int(_init_arg_26898[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_26897[])))
    _init_arg_26897 = glam_release!(_init_arg_26897, glam_args)
    _init_arg_26898 = glam_release!(_init_arg_26898, glam_args)
    _unvisited_in_dense_26899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_26867_stored_26875, _G_T_26867, _G_stored_26872, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_3da3b088c5904a98a7a271936e6a6a53(__G_T_26867_stored_26875, _G_T_26867, _G_stored_26872, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_26899)
    _init_arg_26945 = glam_size(_frontier_26856, 0)
    _init_arg_26946 = glam_size(_frontier_26856, 1)
    __frontier_26856_alt_26944 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_26945[]) * Int(_init_arg_26946[]))), Int(_init_arg_26946[])), Int(_init_arg_26945[])))
    _init_arg_26945 = glam_release!(_init_arg_26945, glam_args)
    _init_arg_26946 = glam_release!(_init_arg_26946, glam_args)
    ___frontier_26856_alt_26944_nnz_count_26948 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__G_T_26867_stored_26875, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_cddb9218a9914155860b606c0cf3c21d(__G_T_26867_stored_26875, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_26856_in_dense_26947)
    _G_stored_26956 = glam_dimension_size(G, 1)
    __G_T_26867_stored_26972 = glam_dimension_size(_G_T_26867, 1)
    _G_stored_26986 = glam_dimension_size(G, 1)
    __G_T_26867_stored_27002 = glam_dimension_size(_G_T_26867, 1)
    _G_stored_27016 = glam_dimension_size(G, 1)
    __G_T_26867_stored_27032 = glam_dimension_size(_G_T_26867, 1)
    _G_stored_27047 = glam_dimension_size(G, 1)
    __G_T_26867_stored_27063 = glam_dimension_size(_G_T_26867, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_85c2bbef8a0241b6858ca73b828eda72(d, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_26856_in_dense_26947 = glam_release!(__frontier_26856_in_dense_26947, glam_args)
        if _frontier_in_dense_26883[]
            _frontier_in_dense_26883 = glam_release!(_frontier_in_dense_26883, glam_args)
            _init_arg_26863 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_26863_local_27521 = Finch.Scalar{0, Int64}(0)
            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d3e3dbe3d69b4ee58af5c086c7c5219e(paths, _frontier_alt_26880, d, H, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_alt_26896, _unvisited_in_dense_26899, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_26863, __init_arg_26863_local_27521, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_26863_local_27521 = glam_release!(__init_arg_26863_local_27521, glam_args)
            _init_arg_26863 = glam_release!(_init_arg_26863, glam_args)
            if _unvisited_in_dense_26899[]
                _unvisited_in_dense_26899 = glam_release!(_unvisited_in_dense_26899, glam_args)
                _unvisited_size_26902 = glam_size(unvisited, 0)
                _unvisited_size_26903 = glam_size(unvisited, 1)
                _unvisited_stored_26904 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                _unvisited_stored_26905 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                _unvisited_est_26906 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_26901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ab52fb4bedd465b8ab3a22be59173fa(_unvisited_stored_26904, _unvisited_stored_26905, _unvisited_size_26902, _unvisited_size_26903, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_26906, _unvisited_use_dense_26901)
                _unvisited_est_26906 = glam_release!(_unvisited_est_26906, glam_args)
                _unvisited_size_26902 = glam_release!(_unvisited_size_26902, glam_args)
                _unvisited_size_26903 = glam_release!(_unvisited_size_26903, glam_args)
                _unvisited_stored_26904 = glam_release!(_unvisited_stored_26904, glam_args)
                _unvisited_stored_26905 = glam_release!(_unvisited_stored_26905, glam_args)
                if _unvisited_use_dense_26901[]
                    _unvisited_nnz_delta_27782 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_27782_local_27868 = Finch.Scalar{0, Int64}(0)
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_26900, ) = kernel_18d85521358d4aec9e7dbb803776b8c7(unvisited, _frontier_alt_26880, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_26900, _unvisited_nnz_delta_27782, __unvisited_nnz_delta_27782_local_27868, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_27782_local_27868 = glam_release!(__unvisited_nnz_delta_27782_local_27868, glam_args)
                    _unvisited_nnz_delta_27782 = glam_release!(_unvisited_nnz_delta_27782, glam_args)
                    _unvisited_use_dense_26901 = glam_release!(_unvisited_use_dense_26901, glam_args)
                    _unvisited_stored_26907 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                    _unvisited_stored_26908 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                    _unvisited_size_26909 = glam_size(unvisited, 0)
                    _unvisited_size_26910 = glam_size(unvisited, 1)
                    _unvisited_use_dense_26901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_26911 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_to_sparse_26911, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_30fb64eecf8f44ed83ee9ac8baf76ce2(_unvisited_stored_26907, _unvisited_stored_26908, _unvisited_size_26909, _unvisited_size_26910, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_26901, _unvisited_to_sparse_26911)
                    _unvisited_size_26909 = glam_release!(_unvisited_size_26909, glam_args)
                    _unvisited_size_26910 = glam_release!(_unvisited_size_26910, glam_args)
                    _unvisited_stored_26907 = glam_release!(_unvisited_stored_26907, glam_args)
                    _unvisited_stored_26908 = glam_release!(_unvisited_stored_26908, glam_args)
                    if _unvisited_to_sparse_26911[]
                        _unvisited_to_sparse_26911 = glam_release!(_unvisited_to_sparse_26911, glam_args)
                        _unvisited_alt_26896 = glam_release!(_unvisited_alt_26896, glam_args)
                        _unvisited_alt_26896 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf84dbeba18b41dda266096deb8d44b4(unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_26896, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_26911 = glam_release!(_unvisited_to_sparse_26911, glam_args)
                    end
                else
                    _unvisited_alt_26896 = glam_release!(_unvisited_alt_26896, glam_args)
                    _unvisited_alt_26896 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8f1bbc0406864179ba405fd430c52abd(unvisited, _frontier_alt_26880, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_26896, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_26899 = glam_release!(_unvisited_in_dense_26899, glam_args)
                _unvisited_size_26912 = glam_size(unvisited, 0)
                _unvisited_size_26913 = glam_size(unvisited, 1)
                __unvisited_alt_26896_stored_26914 = glam_dimension_size(_unvisited_alt_26896, 0)
                __unvisited_alt_26896_stored_26915 = glam_dimension_size(_unvisited_alt_26896, 1)
                _unvisited_est_26916 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_26901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ab52fb4bedd465b8ab3a22be59173fa(__unvisited_alt_26896_stored_26914, __unvisited_alt_26896_stored_26915, _unvisited_size_26912, _unvisited_size_26913, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_26916, _unvisited_use_dense_26901)
                __unvisited_alt_26896_stored_26914 = glam_release!(__unvisited_alt_26896_stored_26914, glam_args)
                __unvisited_alt_26896_stored_26915 = glam_release!(__unvisited_alt_26896_stored_26915, glam_args)
                _unvisited_est_26916 = glam_release!(_unvisited_est_26916, glam_args)
                _unvisited_size_26912 = glam_release!(_unvisited_size_26912, glam_args)
                _unvisited_size_26913 = glam_release!(_unvisited_size_26913, glam_args)
                if _unvisited_use_dense_26901[]
                    _unvisited_nnz_count_26900 = glam_release!(_unvisited_nnz_count_26900, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_26896, 0), finch_size(_unvisited_alt_26896, 1), ))
                    _unvisited_nnz_count_26900 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_26900_local_28292 = Finch.Scalar{0, Int64}(0)
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_26900, ) = kernel_d2e905a127d146019f2108a3ebda6da5(_unvisited_alt_26896, _frontier_alt_26880, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_26900, __unvisited_nnz_count_26900_local_28292, finch_size(_unvisited_alt_26896, 0), finch_size(_unvisited_alt_26896, 1))
                    __unvisited_nnz_count_26900_local_28292 = glam_release!(__unvisited_nnz_count_26900_local_28292, glam_args)
                    _unvisited_use_dense_26901 = glam_release!(_unvisited_use_dense_26901, glam_args)
                    _unvisited_stored_26917 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                    _unvisited_stored_26918 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                    _unvisited_size_26919 = glam_size(unvisited, 0)
                    _unvisited_size_26920 = glam_size(unvisited, 1)
                    _unvisited_use_dense_26901 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_26921 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_to_sparse_26921, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_30fb64eecf8f44ed83ee9ac8baf76ce2(_unvisited_stored_26917, _unvisited_stored_26918, _unvisited_size_26919, _unvisited_size_26920, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_26901, _unvisited_to_sparse_26921)
                    _unvisited_size_26919 = glam_release!(_unvisited_size_26919, glam_args)
                    _unvisited_size_26920 = glam_release!(_unvisited_size_26920, glam_args)
                    _unvisited_stored_26917 = glam_release!(_unvisited_stored_26917, glam_args)
                    _unvisited_stored_26918 = glam_release!(_unvisited_stored_26918, glam_args)
                    if _unvisited_to_sparse_26921[]
                        _unvisited_to_sparse_26921 = glam_release!(_unvisited_to_sparse_26921, glam_args)
                        _unvisited_alt_26896 = glam_release!(_unvisited_alt_26896, glam_args)
                        _unvisited_alt_26896 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf84dbeba18b41dda266096deb8d44b4(unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_26896, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_26921 = glam_release!(_unvisited_to_sparse_26921, glam_args)
                    end
                else
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_dfa1776b5a9a4a0eaee315861ba83191(_unvisited_alt_26896, _frontier_alt_26880, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_26896, 0), finch_size(_unvisited_alt_26896, 1))
                end
            end
            _unvisited_in_dense_26899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, _unvisited_use_dense_26901, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d8f323bd70254705a39e52b1fdb753e1(_unvisited_use_dense_26901, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_26899)
            _frontier_stored_26868 = glam_nnz(_frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, 0)
            if _unvisited_use_dense_26901[]
                _unvisited_use_dense_26901 = glam_release!(_unvisited_use_dense_26901, glam_args)
                _unvisited_stored_26869 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                _frontier_stored_26870 = glam_nnz(_frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, 1)
                _G_size_26871 = glam_size(G, 0)
                _unvisited_stored_26873 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                __G_T_26867_size_26874 = glam_size(_G_T_26867, 0)
                _frontier_size_26876 = glam_size(_frontier_alt_26880, 1)
                _push_pull_cost_26877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_26878 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_26879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _push_pull_condition_26879, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a765737acc174c54aa00d0f1c366f2ea(_frontier_stored_26868, _unvisited_stored_26869, _frontier_stored_26870, _G_size_26871, _G_stored_26872, _unvisited_stored_26873, __G_T_26867_size_26874, __G_T_26867_stored_26875, _frontier_size_26876, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_26877, _push_pull_cost_26878, _push_pull_condition_26879)
                __G_T_26867_size_26874 = glam_release!(__G_T_26867_size_26874, glam_args)
                _G_size_26871 = glam_release!(_G_size_26871, glam_args)
                _frontier_size_26876 = glam_release!(_frontier_size_26876, glam_args)
                _frontier_stored_26868 = glam_release!(_frontier_stored_26868, glam_args)
                _frontier_stored_26870 = glam_release!(_frontier_stored_26870, glam_args)
                _push_pull_cost_26877 = glam_release!(_push_pull_cost_26877, glam_args)
                _push_pull_cost_26878 = glam_release!(_push_pull_cost_26878, glam_args)
                _unvisited_stored_26869 = glam_release!(_unvisited_stored_26869, glam_args)
                _unvisited_stored_26873 = glam_release!(_unvisited_stored_26873, glam_args)
                if _push_pull_condition_26879[]
                    _push_pull_condition_26879 = glam_release!(_push_pull_condition_26879, glam_args)
                    ___frontier_26856_alt_26944_size_26950 = glam_size(__frontier_26856_alt_26944, 0)
                    ___frontier_26856_alt_26944_size_26951 = glam_size(__frontier_26856_alt_26944, 1)
                    __frontier_alt_26880_size_26952 = glam_size(_frontier_alt_26880, 0)
                    _unvisited_stored_26953 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                    __frontier_alt_26880_size_26954 = glam_size(_frontier_alt_26880, 1)
                    _G_size_26955 = glam_size(G, 0)
                    _unvisited_stored_26957 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                    __frontier_26856_est_26958 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26856_use_dense_26949 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26949, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1a266195072e494292a57afb1d7abda9(__frontier_alt_26880_size_26952, _unvisited_stored_26953, __frontier_alt_26880_size_26954, _G_size_26955, _G_stored_26956, _unvisited_stored_26957, ___frontier_26856_alt_26944_size_26950, ___frontier_26856_alt_26944_size_26951, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_est_26958, __frontier_26856_use_dense_26949)
                    ___frontier_26856_alt_26944_size_26950 = glam_release!(___frontier_26856_alt_26944_size_26950, glam_args)
                    ___frontier_26856_alt_26944_size_26951 = glam_release!(___frontier_26856_alt_26944_size_26951, glam_args)
                    __frontier_26856_est_26958 = glam_release!(__frontier_26856_est_26958, glam_args)
                    __frontier_alt_26880_size_26952 = glam_release!(__frontier_alt_26880_size_26952, glam_args)
                    __frontier_alt_26880_size_26954 = glam_release!(__frontier_alt_26880_size_26954, glam_args)
                    _G_size_26955 = glam_release!(_G_size_26955, glam_args)
                    _unvisited_stored_26953 = glam_release!(_unvisited_stored_26953, glam_args)
                    _unvisited_stored_26957 = glam_release!(_unvisited_stored_26957, glam_args)
                    if __frontier_26856_use_dense_26949[]
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
                        __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
                        __frontier_26856_alt_26944 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_26880, 0), finch_size(G, 1), ))
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_26856_alt_26944_nnz_count_26948_local_28828 = Finch.Scalar{0, Int64}(0)
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26856_alt_26944_nnz_count_26948, ) = kernel_f422f2608e9347df82ca05be020962f9(_frontier_alt_26880, G, unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_alt_26896, _unvisited_in_dense_26899, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, ____frontier_26856_alt_26944_nnz_count_26948_local_28828, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), finch_size(G, 1))
                        ____frontier_26856_alt_26944_nnz_count_26948_local_28828 = glam_release!(____frontier_26856_alt_26944_nnz_count_26948_local_28828, glam_args)
                        __frontier_26856_use_dense_26949 = glam_release!(__frontier_26856_use_dense_26949, glam_args)
                        ___frontier_26856_alt_26944_stored_26959 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
                        ___frontier_26856_alt_26944_stored_26960 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
                        ___frontier_26856_alt_26944_size_26961 = glam_size(__frontier_26856_alt_26944, 0)
                        ___frontier_26856_alt_26944_size_26962 = glam_size(__frontier_26856_alt_26944, 1)
                        __frontier_26856_use_dense_26949 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26856_to_sparse_26963 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_to_sparse_26963, __frontier_26856_use_dense_26949, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(___frontier_26856_alt_26944_stored_26959, ___frontier_26856_alt_26944_stored_26960, ___frontier_26856_alt_26944_size_26961, ___frontier_26856_alt_26944_size_26962, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_use_dense_26949, __frontier_26856_to_sparse_26963)
                        ___frontier_26856_alt_26944_size_26961 = glam_release!(___frontier_26856_alt_26944_size_26961, glam_args)
                        ___frontier_26856_alt_26944_size_26962 = glam_release!(___frontier_26856_alt_26944_size_26962, glam_args)
                        ___frontier_26856_alt_26944_stored_26959 = glam_release!(___frontier_26856_alt_26944_stored_26959, glam_args)
                        ___frontier_26856_alt_26944_stored_26960 = glam_release!(___frontier_26856_alt_26944_stored_26960, glam_args)
                        if __frontier_26856_to_sparse_26963[]
                            __frontier_26856_to_sparse_26963 = glam_release!(__frontier_26856_to_sparse_26963, glam_args)
                            _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                            _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26949, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a9d46d6e803d4e188b2227cf66cbcb39(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_use_dense_26949, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                        else
                            __frontier_26856_to_sparse_26963 = glam_release!(__frontier_26856_to_sparse_26963, glam_args)
                        end
                    else
                        _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                        _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_26880, 0), finch_size(G, 1), ))
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26949, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba17306394134e9796a6065b1588c212(_frontier_alt_26880, G, unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26949, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _unvisited_alt_26896, _unvisited_in_dense_26899, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_26856, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), finch_size(G, 1))
                    end
                    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c9887afdb8ef4c5088324474550237bf(__frontier_26856_use_dense_26949, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_in_dense_26947)
                    __frontier_26856_use_dense_26949 = glam_release!(__frontier_26856_use_dense_26949, glam_args)
                else
                    _push_pull_condition_26879 = glam_release!(_push_pull_condition_26879, glam_args)
                    ___frontier_26856_alt_26944_size_26965 = glam_size(__frontier_26856_alt_26944, 0)
                    ___frontier_26856_alt_26944_size_26966 = glam_size(__frontier_26856_alt_26944, 1)
                    __frontier_alt_26880_size_26967 = glam_size(_frontier_alt_26880, 0)
                    _unvisited_stored_26968 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                    __G_T_26867_size_26969 = glam_size(_G_T_26867, 0)
                    _unvisited_stored_26970 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                    __frontier_alt_26880_size_26971 = glam_size(_frontier_alt_26880, 1)
                    __frontier_26856_est_26973 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26856_use_dense_26964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26964, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f48b62a9cae94385bee686286deb1de7(__frontier_alt_26880_size_26967, _unvisited_stored_26968, __G_T_26867_size_26969, _unvisited_stored_26970, __frontier_alt_26880_size_26971, __G_T_26867_stored_26972, ___frontier_26856_alt_26944_size_26965, ___frontier_26856_alt_26944_size_26966, __G_T_26867_stored_26875, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_est_26973, __frontier_26856_use_dense_26964)
                    ___frontier_26856_alt_26944_size_26965 = glam_release!(___frontier_26856_alt_26944_size_26965, glam_args)
                    ___frontier_26856_alt_26944_size_26966 = glam_release!(___frontier_26856_alt_26944_size_26966, glam_args)
                    __G_T_26867_size_26969 = glam_release!(__G_T_26867_size_26969, glam_args)
                    __frontier_26856_est_26973 = glam_release!(__frontier_26856_est_26973, glam_args)
                    __frontier_alt_26880_size_26967 = glam_release!(__frontier_alt_26880_size_26967, glam_args)
                    __frontier_alt_26880_size_26971 = glam_release!(__frontier_alt_26880_size_26971, glam_args)
                    _unvisited_stored_26968 = glam_release!(_unvisited_stored_26968, glam_args)
                    _unvisited_stored_26970 = glam_release!(_unvisited_stored_26970, glam_args)
                    if __frontier_26856_use_dense_26964[]
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
                        __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
                        __frontier_26856_alt_26944 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_26880, 0), finch_size(_G_T_26867, 0), ))
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_29269 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_26856_alt_26944_nnz_count_26948_local_29356 = Finch.Scalar{0, Int64}(0)
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26856_alt_26944_nnz_count_26948, ) = kernel_f4f47a88d8084ca1976e4a9ff800c4a1(_frontier_alt_26880, _G_T_26867, unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, _short_circuit_29269, ____frontier_26856_alt_26944_nnz_count_26948_local_29356, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), finch_size(_G_T_26867, 0))
                        ____frontier_26856_alt_26944_nnz_count_26948_local_29356 = glam_release!(____frontier_26856_alt_26944_nnz_count_26948_local_29356, glam_args)
                        __frontier_26856_use_dense_26964 = glam_release!(__frontier_26856_use_dense_26964, glam_args)
                        _short_circuit_29269 = glam_release!(_short_circuit_29269, glam_args)
                        ___frontier_26856_alt_26944_stored_26974 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
                        ___frontier_26856_alt_26944_stored_26975 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
                        ___frontier_26856_alt_26944_size_26976 = glam_size(__frontier_26856_alt_26944, 0)
                        ___frontier_26856_alt_26944_size_26977 = glam_size(__frontier_26856_alt_26944, 1)
                        __frontier_26856_use_dense_26964 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26856_to_sparse_26978 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_to_sparse_26978, __frontier_26856_use_dense_26964, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(___frontier_26856_alt_26944_stored_26974, ___frontier_26856_alt_26944_stored_26975, ___frontier_26856_alt_26944_size_26976, ___frontier_26856_alt_26944_size_26977, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_use_dense_26964, __frontier_26856_to_sparse_26978)
                        ___frontier_26856_alt_26944_size_26976 = glam_release!(___frontier_26856_alt_26944_size_26976, glam_args)
                        ___frontier_26856_alt_26944_size_26977 = glam_release!(___frontier_26856_alt_26944_size_26977, glam_args)
                        ___frontier_26856_alt_26944_stored_26974 = glam_release!(___frontier_26856_alt_26944_stored_26974, glam_args)
                        ___frontier_26856_alt_26944_stored_26975 = glam_release!(___frontier_26856_alt_26944_stored_26975, glam_args)
                        if __frontier_26856_to_sparse_26978[]
                            __frontier_26856_to_sparse_26978 = glam_release!(__frontier_26856_to_sparse_26978, glam_args)
                            _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                            _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26964, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a9d46d6e803d4e188b2227cf66cbcb39(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_use_dense_26964, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                        else
                            __frontier_26856_to_sparse_26978 = glam_release!(__frontier_26856_to_sparse_26978, glam_args)
                        end
                    else
                        _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                        _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_26880, 0), finch_size(_G_T_26867, 0), ))
                        _short_circuit_29359 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26964, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_0630c71a829b489f97c3c6f3648c9848(_frontier_alt_26880, _G_T_26867, unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26964, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_26856, _short_circuit_29359, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), finch_size(_G_T_26867, 0))
                        _short_circuit_29359 = glam_release!(_short_circuit_29359, glam_args)
                    end
                    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c9887afdb8ef4c5088324474550237bf(__frontier_26856_use_dense_26964, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_in_dense_26947)
                    __frontier_26856_use_dense_26964 = glam_release!(__frontier_26856_use_dense_26964, glam_args)
                end
            else
                _unvisited_use_dense_26901 = glam_release!(_unvisited_use_dense_26901, glam_args)
                _unvisited_stored_26869 = glam_dimension_size(_unvisited_alt_26896, 0)
                _frontier_stored_26870 = glam_nnz(_frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, 1)
                _G_size_26871 = glam_size(G, 0)
                _unvisited_stored_26873 = glam_dimension_size(_unvisited_alt_26896, 1)
                __G_T_26867_size_26874 = glam_size(_G_T_26867, 0)
                _frontier_size_26876 = glam_size(_frontier_alt_26880, 1)
                _push_pull_cost_26877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_26878 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_26879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _push_pull_condition_26879, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a765737acc174c54aa00d0f1c366f2ea(_frontier_stored_26868, _unvisited_stored_26869, _frontier_stored_26870, _G_size_26871, _G_stored_26872, _unvisited_stored_26873, __G_T_26867_size_26874, __G_T_26867_stored_26875, _frontier_size_26876, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_26877, _push_pull_cost_26878, _push_pull_condition_26879)
                __G_T_26867_size_26874 = glam_release!(__G_T_26867_size_26874, glam_args)
                _G_size_26871 = glam_release!(_G_size_26871, glam_args)
                _frontier_size_26876 = glam_release!(_frontier_size_26876, glam_args)
                _frontier_stored_26868 = glam_release!(_frontier_stored_26868, glam_args)
                _frontier_stored_26870 = glam_release!(_frontier_stored_26870, glam_args)
                _push_pull_cost_26877 = glam_release!(_push_pull_cost_26877, glam_args)
                _push_pull_cost_26878 = glam_release!(_push_pull_cost_26878, glam_args)
                _unvisited_stored_26869 = glam_release!(_unvisited_stored_26869, glam_args)
                _unvisited_stored_26873 = glam_release!(_unvisited_stored_26873, glam_args)
                if _push_pull_condition_26879[]
                    _push_pull_condition_26879 = glam_release!(_push_pull_condition_26879, glam_args)
                    ___frontier_26856_alt_26944_size_26980 = glam_size(__frontier_26856_alt_26944, 0)
                    ___frontier_26856_alt_26944_size_26981 = glam_size(__frontier_26856_alt_26944, 1)
                    __frontier_alt_26880_size_26982 = glam_size(_frontier_alt_26880, 0)
                    __unvisited_alt_26896_size_26983 = glam_size(_unvisited_alt_26896, 0)
                    __frontier_alt_26880_size_26984 = glam_size(_frontier_alt_26880, 1)
                    _G_size_26985 = glam_size(G, 0)
                    __unvisited_alt_26896_stored_26987 = glam_dimension_size(_unvisited_alt_26896, 1)
                    __frontier_26856_est_26988 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26856_use_dense_26979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26979, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_206462ef8b954ba2af9cfb1ea1e0a858(__frontier_alt_26880_size_26982, __unvisited_alt_26896_size_26983, __frontier_alt_26880_size_26984, _G_size_26985, _G_stored_26986, __unvisited_alt_26896_stored_26987, ___frontier_26856_alt_26944_size_26980, ___frontier_26856_alt_26944_size_26981, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_est_26988, __frontier_26856_use_dense_26979)
                    ___frontier_26856_alt_26944_size_26980 = glam_release!(___frontier_26856_alt_26944_size_26980, glam_args)
                    ___frontier_26856_alt_26944_size_26981 = glam_release!(___frontier_26856_alt_26944_size_26981, glam_args)
                    __frontier_26856_est_26988 = glam_release!(__frontier_26856_est_26988, glam_args)
                    __frontier_alt_26880_size_26982 = glam_release!(__frontier_alt_26880_size_26982, glam_args)
                    __frontier_alt_26880_size_26984 = glam_release!(__frontier_alt_26880_size_26984, glam_args)
                    __unvisited_alt_26896_size_26983 = glam_release!(__unvisited_alt_26896_size_26983, glam_args)
                    __unvisited_alt_26896_stored_26987 = glam_release!(__unvisited_alt_26896_stored_26987, glam_args)
                    _G_size_26985 = glam_release!(_G_size_26985, glam_args)
                    if __frontier_26856_use_dense_26979[]
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
                        __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
                        __frontier_26856_alt_26944 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_26880, 0), finch_size(G, 1), ))
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_26856_alt_26944_nnz_count_26948_local_29985 = Finch.Scalar{0, Int64}(0)
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26856_alt_26944_nnz_count_26948, ) = kernel_4947504bdca344c19a33b639a3359847(_frontier_alt_26880, G, _unvisited_alt_26896, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_in_dense_26899, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, ____frontier_26856_alt_26944_nnz_count_26948_local_29985, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), finch_size(G, 1))
                        ____frontier_26856_alt_26944_nnz_count_26948_local_29985 = glam_release!(____frontier_26856_alt_26944_nnz_count_26948_local_29985, glam_args)
                        __frontier_26856_use_dense_26979 = glam_release!(__frontier_26856_use_dense_26979, glam_args)
                        ___frontier_26856_alt_26944_stored_26989 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
                        ___frontier_26856_alt_26944_stored_26990 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
                        ___frontier_26856_alt_26944_size_26991 = glam_size(__frontier_26856_alt_26944, 0)
                        ___frontier_26856_alt_26944_size_26992 = glam_size(__frontier_26856_alt_26944, 1)
                        __frontier_26856_use_dense_26979 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26856_to_sparse_26993 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_to_sparse_26993, __frontier_26856_use_dense_26979, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(___frontier_26856_alt_26944_stored_26989, ___frontier_26856_alt_26944_stored_26990, ___frontier_26856_alt_26944_size_26991, ___frontier_26856_alt_26944_size_26992, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_use_dense_26979, __frontier_26856_to_sparse_26993)
                        ___frontier_26856_alt_26944_size_26991 = glam_release!(___frontier_26856_alt_26944_size_26991, glam_args)
                        ___frontier_26856_alt_26944_size_26992 = glam_release!(___frontier_26856_alt_26944_size_26992, glam_args)
                        ___frontier_26856_alt_26944_stored_26989 = glam_release!(___frontier_26856_alt_26944_stored_26989, glam_args)
                        ___frontier_26856_alt_26944_stored_26990 = glam_release!(___frontier_26856_alt_26944_stored_26990, glam_args)
                        if __frontier_26856_to_sparse_26993[]
                            __frontier_26856_to_sparse_26993 = glam_release!(__frontier_26856_to_sparse_26993, glam_args)
                            _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                            _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26979, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a9d46d6e803d4e188b2227cf66cbcb39(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_use_dense_26979, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                        else
                            __frontier_26856_to_sparse_26993 = glam_release!(__frontier_26856_to_sparse_26993, glam_args)
                        end
                    else
                        _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                        _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_26880, 0), finch_size(G, 1), ))
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26979, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9027dd60b4c34c6d891df6fab3dfa30d(_frontier_alt_26880, G, _unvisited_alt_26896, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26979, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _unvisited_in_dense_26899, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), finch_size(G, 1))
                    end
                    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c9887afdb8ef4c5088324474550237bf(__frontier_26856_use_dense_26979, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_in_dense_26947)
                    __frontier_26856_use_dense_26979 = glam_release!(__frontier_26856_use_dense_26979, glam_args)
                else
                    _push_pull_condition_26879 = glam_release!(_push_pull_condition_26879, glam_args)
                    ___frontier_26856_alt_26944_size_26995 = glam_size(__frontier_26856_alt_26944, 0)
                    ___frontier_26856_alt_26944_size_26996 = glam_size(__frontier_26856_alt_26944, 1)
                    __frontier_alt_26880_size_26997 = glam_size(_frontier_alt_26880, 0)
                    __unvisited_alt_26896_size_26998 = glam_size(_unvisited_alt_26896, 0)
                    __G_T_26867_size_26999 = glam_size(_G_T_26867, 0)
                    __unvisited_alt_26896_stored_27000 = glam_dimension_size(_unvisited_alt_26896, 1)
                    __frontier_alt_26880_size_27001 = glam_size(_frontier_alt_26880, 1)
                    __frontier_26856_est_27003 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26856_use_dense_26994 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26994, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_260b7970bcb84e55922ea75cd2dbd64d(__frontier_alt_26880_size_26997, __unvisited_alt_26896_size_26998, __G_T_26867_size_26999, __unvisited_alt_26896_stored_27000, __frontier_alt_26880_size_27001, __G_T_26867_stored_27002, ___frontier_26856_alt_26944_size_26995, ___frontier_26856_alt_26944_size_26996, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_est_27003, __frontier_26856_use_dense_26994)
                    ___frontier_26856_alt_26944_size_26995 = glam_release!(___frontier_26856_alt_26944_size_26995, glam_args)
                    ___frontier_26856_alt_26944_size_26996 = glam_release!(___frontier_26856_alt_26944_size_26996, glam_args)
                    __G_T_26867_size_26999 = glam_release!(__G_T_26867_size_26999, glam_args)
                    __frontier_26856_est_27003 = glam_release!(__frontier_26856_est_27003, glam_args)
                    __frontier_alt_26880_size_26997 = glam_release!(__frontier_alt_26880_size_26997, glam_args)
                    __frontier_alt_26880_size_27001 = glam_release!(__frontier_alt_26880_size_27001, glam_args)
                    __unvisited_alt_26896_size_26998 = glam_release!(__unvisited_alt_26896_size_26998, glam_args)
                    __unvisited_alt_26896_stored_27000 = glam_release!(__unvisited_alt_26896_stored_27000, glam_args)
                    if __frontier_26856_use_dense_26994[]
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
                        __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
                        __frontier_26856_alt_26944 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_26880, 0), finch_size(_G_T_26867, 0), ))
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_30426 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_26856_alt_26944_nnz_count_26948_local_30513 = Finch.Scalar{0, Int64}(0)
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26856_alt_26944_nnz_count_26948, ) = kernel_82964bb8304542dbbd780c6d416cb1f2(_frontier_alt_26880, _G_T_26867, _unvisited_alt_26896, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, _short_circuit_30426, ____frontier_26856_alt_26944_nnz_count_26948_local_30513, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), finch_size(_G_T_26867, 0))
                        ____frontier_26856_alt_26944_nnz_count_26948_local_30513 = glam_release!(____frontier_26856_alt_26944_nnz_count_26948_local_30513, glam_args)
                        __frontier_26856_use_dense_26994 = glam_release!(__frontier_26856_use_dense_26994, glam_args)
                        _short_circuit_30426 = glam_release!(_short_circuit_30426, glam_args)
                        ___frontier_26856_alt_26944_stored_27004 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
                        ___frontier_26856_alt_26944_stored_27005 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
                        ___frontier_26856_alt_26944_size_27006 = glam_size(__frontier_26856_alt_26944, 0)
                        ___frontier_26856_alt_26944_size_27007 = glam_size(__frontier_26856_alt_26944, 1)
                        __frontier_26856_use_dense_26994 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26856_to_sparse_27008 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_to_sparse_27008, __frontier_26856_use_dense_26994, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(___frontier_26856_alt_26944_stored_27004, ___frontier_26856_alt_26944_stored_27005, ___frontier_26856_alt_26944_size_27006, ___frontier_26856_alt_26944_size_27007, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_use_dense_26994, __frontier_26856_to_sparse_27008)
                        ___frontier_26856_alt_26944_size_27006 = glam_release!(___frontier_26856_alt_26944_size_27006, glam_args)
                        ___frontier_26856_alt_26944_size_27007 = glam_release!(___frontier_26856_alt_26944_size_27007, glam_args)
                        ___frontier_26856_alt_26944_stored_27004 = glam_release!(___frontier_26856_alt_26944_stored_27004, glam_args)
                        ___frontier_26856_alt_26944_stored_27005 = glam_release!(___frontier_26856_alt_26944_stored_27005, glam_args)
                        if __frontier_26856_to_sparse_27008[]
                            __frontier_26856_to_sparse_27008 = glam_release!(__frontier_26856_to_sparse_27008, glam_args)
                            _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                            _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26994, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a9d46d6e803d4e188b2227cf66cbcb39(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_use_dense_26994, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                        else
                            __frontier_26856_to_sparse_27008 = glam_release!(__frontier_26856_to_sparse_27008, glam_args)
                        end
                    else
                        _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                        _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_26880, 0), finch_size(_G_T_26867, 0), ))
                        _short_circuit_30516 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26994, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_500f7c1aff4341f795150ac2dd2b0ec8(_frontier_alt_26880, _G_T_26867, _unvisited_alt_26896, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_26994, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, _short_circuit_30516, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), finch_size(_G_T_26867, 0))
                        _short_circuit_30516 = glam_release!(_short_circuit_30516, glam_args)
                    end
                    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c9887afdb8ef4c5088324474550237bf(__frontier_26856_use_dense_26994, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_in_dense_26947)
                    __frontier_26856_use_dense_26994 = glam_release!(__frontier_26856_use_dense_26994, glam_args)
                end
            end
        else
            _frontier_in_dense_26883 = glam_release!(_frontier_in_dense_26883, glam_args)
            _init_arg_26863 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_26863_local_27609 = Finch.Scalar{0, Int64}(0)
            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_715553fe4f9d426fbec9282dc2e87581(paths, frontier, d, H, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, W, bc_update, nS0, unvisited, upd, _init_arg_26863, __init_arg_26863_local_27609, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_26863_local_27609 = glam_release!(__init_arg_26863_local_27609, glam_args)
            _init_arg_26863 = glam_release!(_init_arg_26863, glam_args)
            if _unvisited_in_dense_26899[]
                _unvisited_in_dense_26899 = glam_release!(_unvisited_in_dense_26899, glam_args)
                _unvisited_size_26923 = glam_size(unvisited, 0)
                _unvisited_size_26924 = glam_size(unvisited, 1)
                _unvisited_stored_26925 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                _unvisited_stored_26926 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                _unvisited_est_26927 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_26922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ab52fb4bedd465b8ab3a22be59173fa(_unvisited_stored_26925, _unvisited_stored_26926, _unvisited_size_26923, _unvisited_size_26924, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_26927, _unvisited_use_dense_26922)
                _unvisited_est_26927 = glam_release!(_unvisited_est_26927, glam_args)
                _unvisited_size_26923 = glam_release!(_unvisited_size_26923, glam_args)
                _unvisited_size_26924 = glam_release!(_unvisited_size_26924, glam_args)
                _unvisited_stored_26925 = glam_release!(_unvisited_stored_26925, glam_args)
                _unvisited_stored_26926 = glam_release!(_unvisited_stored_26926, glam_args)
                if _unvisited_use_dense_26922[]
                    _unvisited_nnz_delta_31030 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_31030_local_31116 = Finch.Scalar{0, Int64}(0)
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_26900, ) = kernel_8ada0d76edef4167ac27f3adc8dc54f8(unvisited, frontier, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_26900, _unvisited_nnz_delta_31030, __unvisited_nnz_delta_31030_local_31116, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_31030_local_31116 = glam_release!(__unvisited_nnz_delta_31030_local_31116, glam_args)
                    _unvisited_nnz_delta_31030 = glam_release!(_unvisited_nnz_delta_31030, glam_args)
                    _unvisited_use_dense_26922 = glam_release!(_unvisited_use_dense_26922, glam_args)
                    _unvisited_stored_26928 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                    _unvisited_stored_26929 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                    _unvisited_size_26930 = glam_size(unvisited, 0)
                    _unvisited_size_26931 = glam_size(unvisited, 1)
                    _unvisited_use_dense_26922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_26932 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_to_sparse_26932, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_30fb64eecf8f44ed83ee9ac8baf76ce2(_unvisited_stored_26928, _unvisited_stored_26929, _unvisited_size_26930, _unvisited_size_26931, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_26922, _unvisited_to_sparse_26932)
                    _unvisited_size_26930 = glam_release!(_unvisited_size_26930, glam_args)
                    _unvisited_size_26931 = glam_release!(_unvisited_size_26931, glam_args)
                    _unvisited_stored_26928 = glam_release!(_unvisited_stored_26928, glam_args)
                    _unvisited_stored_26929 = glam_release!(_unvisited_stored_26929, glam_args)
                    if _unvisited_to_sparse_26932[]
                        _unvisited_to_sparse_26932 = glam_release!(_unvisited_to_sparse_26932, glam_args)
                        _unvisited_alt_26896 = glam_release!(_unvisited_alt_26896, glam_args)
                        _unvisited_alt_26896 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf84dbeba18b41dda266096deb8d44b4(unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_26896, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_26932 = glam_release!(_unvisited_to_sparse_26932, glam_args)
                    end
                else
                    _unvisited_alt_26896 = glam_release!(_unvisited_alt_26896, glam_args)
                    _unvisited_alt_26896 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_7999ecbb99b343a3a25bb21cd0f94ced(unvisited, frontier, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_use_dense_26922, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_26896, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_26899 = glam_release!(_unvisited_in_dense_26899, glam_args)
                _unvisited_size_26933 = glam_size(unvisited, 0)
                _unvisited_size_26934 = glam_size(unvisited, 1)
                __unvisited_alt_26896_stored_26935 = glam_dimension_size(_unvisited_alt_26896, 0)
                __unvisited_alt_26896_stored_26936 = glam_dimension_size(_unvisited_alt_26896, 1)
                _unvisited_est_26937 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_26922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2ab52fb4bedd465b8ab3a22be59173fa(__unvisited_alt_26896_stored_26935, __unvisited_alt_26896_stored_26936, _unvisited_size_26933, _unvisited_size_26934, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_26937, _unvisited_use_dense_26922)
                __unvisited_alt_26896_stored_26935 = glam_release!(__unvisited_alt_26896_stored_26935, glam_args)
                __unvisited_alt_26896_stored_26936 = glam_release!(__unvisited_alt_26896_stored_26936, glam_args)
                _unvisited_est_26937 = glam_release!(_unvisited_est_26937, glam_args)
                _unvisited_size_26933 = glam_release!(_unvisited_size_26933, glam_args)
                _unvisited_size_26934 = glam_release!(_unvisited_size_26934, glam_args)
                if _unvisited_use_dense_26922[]
                    _unvisited_nnz_count_26900 = glam_release!(_unvisited_nnz_count_26900, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_26896, 0), finch_size(_unvisited_alt_26896, 1), ))
                    _unvisited_nnz_count_26900 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_26900_local_31540 = Finch.Scalar{0, Int64}(0)
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_26900, ) = kernel_97b43ebd57e84d96921bbfae8504be5b(_unvisited_alt_26896, frontier, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_26900, __unvisited_nnz_count_26900_local_31540, finch_size(_unvisited_alt_26896, 0), finch_size(_unvisited_alt_26896, 1))
                    __unvisited_nnz_count_26900_local_31540 = glam_release!(__unvisited_nnz_count_26900_local_31540, glam_args)
                    _unvisited_use_dense_26922 = glam_release!(_unvisited_use_dense_26922, glam_args)
                    _unvisited_stored_26938 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                    _unvisited_stored_26939 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                    _unvisited_size_26940 = glam_size(unvisited, 0)
                    _unvisited_size_26941 = glam_size(unvisited, 1)
                    _unvisited_use_dense_26922 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_26942 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_to_sparse_26942, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_30fb64eecf8f44ed83ee9ac8baf76ce2(_unvisited_stored_26938, _unvisited_stored_26939, _unvisited_size_26940, _unvisited_size_26941, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_26922, _unvisited_to_sparse_26942)
                    _unvisited_size_26940 = glam_release!(_unvisited_size_26940, glam_args)
                    _unvisited_size_26941 = glam_release!(_unvisited_size_26941, glam_args)
                    _unvisited_stored_26938 = glam_release!(_unvisited_stored_26938, glam_args)
                    _unvisited_stored_26939 = glam_release!(_unvisited_stored_26939, glam_args)
                    if _unvisited_to_sparse_26942[]
                        _unvisited_to_sparse_26942 = glam_release!(_unvisited_to_sparse_26942, glam_args)
                        _unvisited_alt_26896 = glam_release!(_unvisited_alt_26896, glam_args)
                        _unvisited_alt_26896 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf84dbeba18b41dda266096deb8d44b4(unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_26896, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_26942 = glam_release!(_unvisited_to_sparse_26942, glam_args)
                    end
                else
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_4acf9e2e73bd40169d42bbcf7ef77497(_unvisited_alt_26896, frontier, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_use_dense_26922, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_26896, 0), finch_size(_unvisited_alt_26896, 1))
                end
            end
            _unvisited_in_dense_26899 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, _unvisited_use_dense_26922, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d8f323bd70254705a39e52b1fdb753e1(_unvisited_use_dense_26922, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_26899)
            _frontier_stored_26868 = glam_dimension_size(frontier, 0)
            if _unvisited_use_dense_26922[]
                _unvisited_use_dense_26922 = glam_release!(_unvisited_use_dense_26922, glam_args)
                _unvisited_stored_26869 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                _frontier_stored_26870 = glam_dimension_size(frontier, 1)
                _G_size_26871 = glam_size(G, 0)
                _unvisited_stored_26873 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                __G_T_26867_size_26874 = glam_size(_G_T_26867, 0)
                _frontier_size_26876 = glam_size(frontier, 1)
                _push_pull_cost_26877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_26878 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_26879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _push_pull_condition_26879, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a765737acc174c54aa00d0f1c366f2ea(_frontier_stored_26868, _unvisited_stored_26869, _frontier_stored_26870, _G_size_26871, _G_stored_26872, _unvisited_stored_26873, __G_T_26867_size_26874, __G_T_26867_stored_26875, _frontier_size_26876, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_26877, _push_pull_cost_26878, _push_pull_condition_26879)
                __G_T_26867_size_26874 = glam_release!(__G_T_26867_size_26874, glam_args)
                _G_size_26871 = glam_release!(_G_size_26871, glam_args)
                _frontier_size_26876 = glam_release!(_frontier_size_26876, glam_args)
                _frontier_stored_26868 = glam_release!(_frontier_stored_26868, glam_args)
                _frontier_stored_26870 = glam_release!(_frontier_stored_26870, glam_args)
                _push_pull_cost_26877 = glam_release!(_push_pull_cost_26877, glam_args)
                _push_pull_cost_26878 = glam_release!(_push_pull_cost_26878, glam_args)
                _unvisited_stored_26869 = glam_release!(_unvisited_stored_26869, glam_args)
                _unvisited_stored_26873 = glam_release!(_unvisited_stored_26873, glam_args)
                if _push_pull_condition_26879[]
                    _push_pull_condition_26879 = glam_release!(_push_pull_condition_26879, glam_args)
                    ___frontier_26856_alt_26944_size_27010 = glam_size(__frontier_26856_alt_26944, 0)
                    ___frontier_26856_alt_26944_size_27011 = glam_size(__frontier_26856_alt_26944, 1)
                    _frontier_stored_27012 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_27013 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                    _frontier_stored_27014 = glam_dimension_size(frontier, 1)
                    _G_size_27015 = glam_size(G, 0)
                    _unvisited_stored_27017 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                    __frontier_26856_est_27018 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26856_use_dense_27009 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27009, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_3139dec6f02a410b9c5f8cde51cbddb4(_frontier_stored_27012, _unvisited_stored_27013, _frontier_stored_27014, _G_size_27015, _G_stored_27016, _unvisited_stored_27017, ___frontier_26856_alt_26944_size_27010, ___frontier_26856_alt_26944_size_27011, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_est_27018, __frontier_26856_use_dense_27009)
                    ___frontier_26856_alt_26944_size_27010 = glam_release!(___frontier_26856_alt_26944_size_27010, glam_args)
                    ___frontier_26856_alt_26944_size_27011 = glam_release!(___frontier_26856_alt_26944_size_27011, glam_args)
                    __frontier_26856_est_27018 = glam_release!(__frontier_26856_est_27018, glam_args)
                    _G_size_27015 = glam_release!(_G_size_27015, glam_args)
                    _frontier_stored_27012 = glam_release!(_frontier_stored_27012, glam_args)
                    _frontier_stored_27014 = glam_release!(_frontier_stored_27014, glam_args)
                    _unvisited_stored_27013 = glam_release!(_unvisited_stored_27013, glam_args)
                    _unvisited_stored_27017 = glam_release!(_unvisited_stored_27017, glam_args)
                    if __frontier_26856_use_dense_27009[]
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
                        __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
                        __frontier_26856_alt_26944 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_26856_alt_26944_nnz_count_26948_local_32076 = Finch.Scalar{0, Int64}(0)
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26856_alt_26944_nnz_count_26948, ) = kernel_0c4ff85ffda842e5b45385d304389c99(frontier, G, unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, H, W, bc_update, d, nS0, paths, upd, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, ____frontier_26856_alt_26944_nnz_count_26948_local_32076, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_26856_alt_26944_nnz_count_26948_local_32076 = glam_release!(____frontier_26856_alt_26944_nnz_count_26948_local_32076, glam_args)
                        __frontier_26856_use_dense_27009 = glam_release!(__frontier_26856_use_dense_27009, glam_args)
                        ___frontier_26856_alt_26944_stored_27019 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
                        ___frontier_26856_alt_26944_stored_27020 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
                        ___frontier_26856_alt_26944_size_27021 = glam_size(__frontier_26856_alt_26944, 0)
                        ___frontier_26856_alt_26944_size_27022 = glam_size(__frontier_26856_alt_26944, 1)
                        __frontier_26856_use_dense_27009 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26856_to_sparse_27023 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_to_sparse_27023, __frontier_26856_use_dense_27009, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(___frontier_26856_alt_26944_stored_27019, ___frontier_26856_alt_26944_stored_27020, ___frontier_26856_alt_26944_size_27021, ___frontier_26856_alt_26944_size_27022, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_use_dense_27009, __frontier_26856_to_sparse_27023)
                        ___frontier_26856_alt_26944_size_27021 = glam_release!(___frontier_26856_alt_26944_size_27021, glam_args)
                        ___frontier_26856_alt_26944_size_27022 = glam_release!(___frontier_26856_alt_26944_size_27022, glam_args)
                        ___frontier_26856_alt_26944_stored_27019 = glam_release!(___frontier_26856_alt_26944_stored_27019, glam_args)
                        ___frontier_26856_alt_26944_stored_27020 = glam_release!(___frontier_26856_alt_26944_stored_27020, glam_args)
                        if __frontier_26856_to_sparse_27023[]
                            __frontier_26856_to_sparse_27023 = glam_release!(__frontier_26856_to_sparse_27023, glam_args)
                            _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                            _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27009, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a9d46d6e803d4e188b2227cf66cbcb39(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_use_dense_27009, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                        else
                            __frontier_26856_to_sparse_27023 = glam_release!(__frontier_26856_to_sparse_27023, glam_args)
                        end
                    else
                        _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                        _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27009, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8ab7d5fda77640d498c1db6d5ab9bcf0(frontier, G, unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27009, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, H, W, bc_update, d, nS0, paths, upd, _frontier_26856, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c9887afdb8ef4c5088324474550237bf(__frontier_26856_use_dense_27009, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_in_dense_26947)
                    __frontier_26856_use_dense_27009 = glam_release!(__frontier_26856_use_dense_27009, glam_args)
                else
                    _push_pull_condition_26879 = glam_release!(_push_pull_condition_26879, glam_args)
                    ___frontier_26856_alt_26944_size_27025 = glam_size(__frontier_26856_alt_26944, 0)
                    ___frontier_26856_alt_26944_size_27026 = glam_size(__frontier_26856_alt_26944, 1)
                    _frontier_stored_27027 = glam_dimension_size(frontier, 0)
                    _unvisited_stored_27028 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 0)
                    __G_T_26867_size_27029 = glam_size(_G_T_26867, 0)
                    _unvisited_stored_27030 = glam_nnz(unvisited, _unvisited_nnz_count_26900, 1)
                    _frontier_stored_27031 = glam_dimension_size(frontier, 1)
                    _frontier_size_27033 = glam_size(frontier, 1)
                    __frontier_26856_est_27034 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26856_use_dense_27024 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27024, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_052f5e91690f477c852ca3b86de6d14f(_frontier_stored_27027, _unvisited_stored_27028, __G_T_26867_size_27029, _unvisited_stored_27030, _frontier_stored_27031, __G_T_26867_stored_27032, _frontier_size_27033, ___frontier_26856_alt_26944_size_27025, ___frontier_26856_alt_26944_size_27026, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_est_27034, __frontier_26856_use_dense_27024)
                    ___frontier_26856_alt_26944_size_27025 = glam_release!(___frontier_26856_alt_26944_size_27025, glam_args)
                    ___frontier_26856_alt_26944_size_27026 = glam_release!(___frontier_26856_alt_26944_size_27026, glam_args)
                    __G_T_26867_size_27029 = glam_release!(__G_T_26867_size_27029, glam_args)
                    __frontier_26856_est_27034 = glam_release!(__frontier_26856_est_27034, glam_args)
                    _frontier_size_27033 = glam_release!(_frontier_size_27033, glam_args)
                    _frontier_stored_27027 = glam_release!(_frontier_stored_27027, glam_args)
                    _frontier_stored_27031 = glam_release!(_frontier_stored_27031, glam_args)
                    _unvisited_stored_27028 = glam_release!(_unvisited_stored_27028, glam_args)
                    _unvisited_stored_27030 = glam_release!(_unvisited_stored_27030, glam_args)
                    if __frontier_26856_use_dense_27024[]
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
                        __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
                        __frontier_26856_alt_26944 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_26867, 0), ))
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_32519 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_26856_alt_26944_nnz_count_26948_local_32606 = Finch.Scalar{0, Int64}(0)
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26856_alt_26944_nnz_count_26948, ) = kernel_bea48f12a1e64f50ba6b25cf50f26922(frontier, _G_T_26867, unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, upd, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, _short_circuit_32519, ____frontier_26856_alt_26944_nnz_count_26948_local_32606, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_26867, 0))
                        ____frontier_26856_alt_26944_nnz_count_26948_local_32606 = glam_release!(____frontier_26856_alt_26944_nnz_count_26948_local_32606, glam_args)
                        __frontier_26856_use_dense_27024 = glam_release!(__frontier_26856_use_dense_27024, glam_args)
                        _short_circuit_32519 = glam_release!(_short_circuit_32519, glam_args)
                        ___frontier_26856_alt_26944_stored_27035 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
                        ___frontier_26856_alt_26944_stored_27036 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
                        ___frontier_26856_alt_26944_size_27037 = glam_size(__frontier_26856_alt_26944, 0)
                        ___frontier_26856_alt_26944_size_27038 = glam_size(__frontier_26856_alt_26944, 1)
                        __frontier_26856_use_dense_27024 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26856_to_sparse_27039 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_to_sparse_27039, __frontier_26856_use_dense_27024, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(___frontier_26856_alt_26944_stored_27035, ___frontier_26856_alt_26944_stored_27036, ___frontier_26856_alt_26944_size_27037, ___frontier_26856_alt_26944_size_27038, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_use_dense_27024, __frontier_26856_to_sparse_27039)
                        ___frontier_26856_alt_26944_size_27037 = glam_release!(___frontier_26856_alt_26944_size_27037, glam_args)
                        ___frontier_26856_alt_26944_size_27038 = glam_release!(___frontier_26856_alt_26944_size_27038, glam_args)
                        ___frontier_26856_alt_26944_stored_27035 = glam_release!(___frontier_26856_alt_26944_stored_27035, glam_args)
                        ___frontier_26856_alt_26944_stored_27036 = glam_release!(___frontier_26856_alt_26944_stored_27036, glam_args)
                        if __frontier_26856_to_sparse_27039[]
                            __frontier_26856_to_sparse_27039 = glam_release!(__frontier_26856_to_sparse_27039, glam_args)
                            _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                            _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27024, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a9d46d6e803d4e188b2227cf66cbcb39(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_use_dense_27024, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                        else
                            __frontier_26856_to_sparse_27039 = glam_release!(__frontier_26856_to_sparse_27039, glam_args)
                        end
                    else
                        _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                        _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_26867, 0), ))
                        _short_circuit_32609 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27024, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b90a2897fa9d4d52a56008d6d3114ec3(frontier, _G_T_26867, unvisited, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27024, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, upd, _frontier_26856, _short_circuit_32609, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_26867, 0))
                        _short_circuit_32609 = glam_release!(_short_circuit_32609, glam_args)
                    end
                    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c9887afdb8ef4c5088324474550237bf(__frontier_26856_use_dense_27024, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_in_dense_26947)
                    __frontier_26856_use_dense_27024 = glam_release!(__frontier_26856_use_dense_27024, glam_args)
                end
            else
                _unvisited_use_dense_26922 = glam_release!(_unvisited_use_dense_26922, glam_args)
                _unvisited_stored_26869 = glam_dimension_size(_unvisited_alt_26896, 0)
                _frontier_stored_26870 = glam_dimension_size(frontier, 1)
                _G_size_26871 = glam_size(G, 0)
                _unvisited_stored_26873 = glam_dimension_size(_unvisited_alt_26896, 1)
                __G_T_26867_size_26874 = glam_size(_G_T_26867, 0)
                _frontier_size_26876 = glam_size(frontier, 1)
                _push_pull_cost_26877 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_cost_26878 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _push_pull_condition_26879 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _push_pull_condition_26879, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a765737acc174c54aa00d0f1c366f2ea(_frontier_stored_26868, _unvisited_stored_26869, _frontier_stored_26870, _G_size_26871, _G_stored_26872, _unvisited_stored_26873, __G_T_26867_size_26874, __G_T_26867_stored_26875, _frontier_size_26876, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _push_pull_cost_26877, _push_pull_cost_26878, _push_pull_condition_26879)
                __G_T_26867_size_26874 = glam_release!(__G_T_26867_size_26874, glam_args)
                _G_size_26871 = glam_release!(_G_size_26871, glam_args)
                _frontier_size_26876 = glam_release!(_frontier_size_26876, glam_args)
                _frontier_stored_26868 = glam_release!(_frontier_stored_26868, glam_args)
                _frontier_stored_26870 = glam_release!(_frontier_stored_26870, glam_args)
                _push_pull_cost_26877 = glam_release!(_push_pull_cost_26877, glam_args)
                _push_pull_cost_26878 = glam_release!(_push_pull_cost_26878, glam_args)
                _unvisited_stored_26869 = glam_release!(_unvisited_stored_26869, glam_args)
                _unvisited_stored_26873 = glam_release!(_unvisited_stored_26873, glam_args)
                if _push_pull_condition_26879[]
                    _push_pull_condition_26879 = glam_release!(_push_pull_condition_26879, glam_args)
                    ___frontier_26856_alt_26944_size_27041 = glam_size(__frontier_26856_alt_26944, 0)
                    ___frontier_26856_alt_26944_size_27042 = glam_size(__frontier_26856_alt_26944, 1)
                    _frontier_stored_27043 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_26896_size_27044 = glam_size(_unvisited_alt_26896, 0)
                    _frontier_stored_27045 = glam_dimension_size(frontier, 1)
                    _G_size_27046 = glam_size(G, 0)
                    __unvisited_alt_26896_stored_27048 = glam_dimension_size(_unvisited_alt_26896, 1)
                    __frontier_26856_est_27049 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26856_use_dense_27040 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27040, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_099c7d77d11249f38da52456f7ddeda6(_frontier_stored_27043, __unvisited_alt_26896_size_27044, _frontier_stored_27045, _G_size_27046, _G_stored_27047, __unvisited_alt_26896_stored_27048, ___frontier_26856_alt_26944_size_27041, ___frontier_26856_alt_26944_size_27042, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_est_27049, __frontier_26856_use_dense_27040)
                    ___frontier_26856_alt_26944_size_27041 = glam_release!(___frontier_26856_alt_26944_size_27041, glam_args)
                    ___frontier_26856_alt_26944_size_27042 = glam_release!(___frontier_26856_alt_26944_size_27042, glam_args)
                    __frontier_26856_est_27049 = glam_release!(__frontier_26856_est_27049, glam_args)
                    __unvisited_alt_26896_size_27044 = glam_release!(__unvisited_alt_26896_size_27044, glam_args)
                    __unvisited_alt_26896_stored_27048 = glam_release!(__unvisited_alt_26896_stored_27048, glam_args)
                    _G_size_27046 = glam_release!(_G_size_27046, glam_args)
                    _frontier_stored_27043 = glam_release!(_frontier_stored_27043, glam_args)
                    _frontier_stored_27045 = glam_release!(_frontier_stored_27045, glam_args)
                    if __frontier_26856_use_dense_27040[]
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
                        __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
                        __frontier_26856_alt_26944 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        ____frontier_26856_alt_26944_nnz_count_26948_local_33235 = Finch.Scalar{0, Int64}(0)
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26856_alt_26944_nnz_count_26948, ) = kernel_0ab7a442aeea44d5a87f286b9098bbf8(frontier, G, _unvisited_alt_26896, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_in_dense_26899, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, ____frontier_26856_alt_26944_nnz_count_26948_local_33235, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                        ____frontier_26856_alt_26944_nnz_count_26948_local_33235 = glam_release!(____frontier_26856_alt_26944_nnz_count_26948_local_33235, glam_args)
                        __frontier_26856_use_dense_27040 = glam_release!(__frontier_26856_use_dense_27040, glam_args)
                        ___frontier_26856_alt_26944_stored_27050 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
                        ___frontier_26856_alt_26944_stored_27051 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
                        ___frontier_26856_alt_26944_size_27052 = glam_size(__frontier_26856_alt_26944, 0)
                        ___frontier_26856_alt_26944_size_27053 = glam_size(__frontier_26856_alt_26944, 1)
                        __frontier_26856_use_dense_27040 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26856_to_sparse_27054 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_to_sparse_27054, __frontier_26856_use_dense_27040, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(___frontier_26856_alt_26944_stored_27050, ___frontier_26856_alt_26944_stored_27051, ___frontier_26856_alt_26944_size_27052, ___frontier_26856_alt_26944_size_27053, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_use_dense_27040, __frontier_26856_to_sparse_27054)
                        ___frontier_26856_alt_26944_size_27052 = glam_release!(___frontier_26856_alt_26944_size_27052, glam_args)
                        ___frontier_26856_alt_26944_size_27053 = glam_release!(___frontier_26856_alt_26944_size_27053, glam_args)
                        ___frontier_26856_alt_26944_stored_27050 = glam_release!(___frontier_26856_alt_26944_stored_27050, glam_args)
                        ___frontier_26856_alt_26944_stored_27051 = glam_release!(___frontier_26856_alt_26944_stored_27051, glam_args)
                        if __frontier_26856_to_sparse_27054[]
                            __frontier_26856_to_sparse_27054 = glam_release!(__frontier_26856_to_sparse_27054, glam_args)
                            _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                            _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27040, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a9d46d6e803d4e188b2227cf66cbcb39(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_use_dense_27040, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                        else
                            __frontier_26856_to_sparse_27054 = glam_release!(__frontier_26856_to_sparse_27054, glam_args)
                        end
                    else
                        _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                        _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27040, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8994c9ca82234c32b373b7f1b7f2792c(frontier, G, _unvisited_alt_26896, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27040, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_in_dense_26899, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_26856, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    end
                    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c9887afdb8ef4c5088324474550237bf(__frontier_26856_use_dense_27040, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_in_dense_26947)
                    __frontier_26856_use_dense_27040 = glam_release!(__frontier_26856_use_dense_27040, glam_args)
                else
                    _push_pull_condition_26879 = glam_release!(_push_pull_condition_26879, glam_args)
                    ___frontier_26856_alt_26944_size_27056 = glam_size(__frontier_26856_alt_26944, 0)
                    ___frontier_26856_alt_26944_size_27057 = glam_size(__frontier_26856_alt_26944, 1)
                    _frontier_stored_27058 = glam_dimension_size(frontier, 0)
                    __unvisited_alt_26896_size_27059 = glam_size(_unvisited_alt_26896, 0)
                    __G_T_26867_size_27060 = glam_size(_G_T_26867, 0)
                    __unvisited_alt_26896_stored_27061 = glam_dimension_size(_unvisited_alt_26896, 1)
                    _frontier_stored_27062 = glam_dimension_size(frontier, 1)
                    _frontier_size_27064 = glam_size(frontier, 1)
                    __frontier_26856_est_27065 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __frontier_26856_use_dense_27055 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27055, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_891f280484a545839e9c13cfe8f6ac1d(_frontier_stored_27058, __unvisited_alt_26896_size_27059, __G_T_26867_size_27060, __unvisited_alt_26896_stored_27061, _frontier_stored_27062, __G_T_26867_stored_27063, _frontier_size_27064, ___frontier_26856_alt_26944_size_27056, ___frontier_26856_alt_26944_size_27057, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_est_27065, __frontier_26856_use_dense_27055)
                    ___frontier_26856_alt_26944_size_27056 = glam_release!(___frontier_26856_alt_26944_size_27056, glam_args)
                    ___frontier_26856_alt_26944_size_27057 = glam_release!(___frontier_26856_alt_26944_size_27057, glam_args)
                    __G_T_26867_size_27060 = glam_release!(__G_T_26867_size_27060, glam_args)
                    __frontier_26856_est_27065 = glam_release!(__frontier_26856_est_27065, glam_args)
                    __unvisited_alt_26896_size_27059 = glam_release!(__unvisited_alt_26896_size_27059, glam_args)
                    __unvisited_alt_26896_stored_27061 = glam_release!(__unvisited_alt_26896_stored_27061, glam_args)
                    _frontier_size_27064 = glam_release!(_frontier_size_27064, glam_args)
                    _frontier_stored_27058 = glam_release!(_frontier_stored_27058, glam_args)
                    _frontier_stored_27062 = glam_release!(_frontier_stored_27062, glam_args)
                    if __frontier_26856_use_dense_27055[]
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
                        __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
                        __frontier_26856_alt_26944 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(_G_T_26867, 0), ))
                        ___frontier_26856_alt_26944_nnz_count_26948 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _short_circuit_33678 = Finch.ShortCircuitScalar{0.0, Float64}()
                        ____frontier_26856_alt_26944_nnz_count_26948_local_33765 = Finch.Scalar{0, Int64}(0)
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_26856_alt_26944_nnz_count_26948, ) = kernel_a7a67b7a80434ab8a9a20e65d1c32832(frontier, _G_T_26867, _unvisited_alt_26896, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, _short_circuit_33678, ____frontier_26856_alt_26944_nnz_count_26948_local_33765, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_26867, 0))
                        ____frontier_26856_alt_26944_nnz_count_26948_local_33765 = glam_release!(____frontier_26856_alt_26944_nnz_count_26948_local_33765, glam_args)
                        __frontier_26856_use_dense_27055 = glam_release!(__frontier_26856_use_dense_27055, glam_args)
                        _short_circuit_33678 = glam_release!(_short_circuit_33678, glam_args)
                        ___frontier_26856_alt_26944_stored_27066 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
                        ___frontier_26856_alt_26944_stored_27067 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
                        ___frontier_26856_alt_26944_size_27068 = glam_size(__frontier_26856_alt_26944, 0)
                        ___frontier_26856_alt_26944_size_27069 = glam_size(__frontier_26856_alt_26944, 1)
                        __frontier_26856_use_dense_27055 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __frontier_26856_to_sparse_27070 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_to_sparse_27070, __frontier_26856_use_dense_27055, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ba81f3db50c74d3ca1e8435ea9bc2a15(___frontier_26856_alt_26944_stored_27066, ___frontier_26856_alt_26944_stored_27067, ___frontier_26856_alt_26944_size_27068, ___frontier_26856_alt_26944_size_27069, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_use_dense_27055, __frontier_26856_to_sparse_27070)
                        ___frontier_26856_alt_26944_size_27068 = glam_release!(___frontier_26856_alt_26944_size_27068, glam_args)
                        ___frontier_26856_alt_26944_size_27069 = glam_release!(___frontier_26856_alt_26944_size_27069, glam_args)
                        ___frontier_26856_alt_26944_stored_27066 = glam_release!(___frontier_26856_alt_26944_stored_27066, glam_args)
                        ___frontier_26856_alt_26944_stored_27067 = glam_release!(___frontier_26856_alt_26944_stored_27067, glam_args)
                        if __frontier_26856_to_sparse_27070[]
                            __frontier_26856_to_sparse_27070 = glam_release!(__frontier_26856_to_sparse_27070, glam_args)
                            _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                            _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27055, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a9d46d6e803d4e188b2227cf66cbcb39(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_use_dense_27055, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_26856, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                        else
                            __frontier_26856_to_sparse_27070 = glam_release!(__frontier_26856_to_sparse_27070, glam_args)
                        end
                    else
                        _frontier_26856 = glam_release!(_frontier_26856, glam_args)
                        _frontier_26856 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(_G_T_26867, 0), ))
                        _short_circuit_33768 = Finch.ShortCircuitScalar{0.0, Float64}()
                        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27055, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_1bf99ade9159479ca1872969112bfba7(frontier, _G_T_26867, _unvisited_alt_26896, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_use_dense_27055, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_26856, _short_circuit_33768, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(_G_T_26867, 0))
                        _short_circuit_33768 = glam_release!(_short_circuit_33768, glam_args)
                    end
                    __frontier_26856_in_dense_26947 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_c9887afdb8ef4c5088324474550237bf(__frontier_26856_use_dense_27055, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_26856_in_dense_26947)
                    __frontier_26856_use_dense_27055 = glam_release!(__frontier_26856_use_dense_27055, glam_args)
                end
            end
        end
        __frontier_alt_26880_size_26886 = glam_size(_frontier_alt_26880, 0)
        __frontier_alt_26880_size_26887 = glam_size(_frontier_alt_26880, 1)
        if __frontier_26856_in_dense_26947[]
            __frontier_26856_stored_26888 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 0)
            __frontier_26856_stored_26889 = glam_nnz(__frontier_26856_alt_26944, ___frontier_26856_alt_26944_nnz_count_26948, 1)
            _frontier_est_26890 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_26885 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b43f7a676b174fabadc405bfc055c6be(__frontier_26856_stored_26888, __frontier_26856_stored_26889, __frontier_alt_26880_size_26886, __frontier_alt_26880_size_26887, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_26890, _frontier_use_dense_26885)
            __frontier_26856_stored_26888 = glam_release!(__frontier_26856_stored_26888, glam_args)
            __frontier_26856_stored_26889 = glam_release!(__frontier_26856_stored_26889, glam_args)
            __frontier_alt_26880_size_26886 = glam_release!(__frontier_alt_26880_size_26886, glam_args)
            __frontier_alt_26880_size_26887 = glam_release!(__frontier_alt_26880_size_26887, glam_args)
            _frontier_est_26890 = glam_release!(_frontier_est_26890, glam_args)
            if _frontier_use_dense_26885[]
                __frontier_alt_26880_nnz_count_26884 = glam_release!(__frontier_alt_26880_nnz_count_26884, glam_args)
                _frontier_alt_26880 = glam_release!(_frontier_alt_26880, glam_args)
                _frontier_alt_26880 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                __frontier_alt_26880_nnz_count_26884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_26880_nnz_count_26884_local_34375 = Finch.Scalar{0, Int64}(0)
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_26880_nnz_count_26884, ) = kernel_593eb5f41a0f484ebb29bcf4acb2e62a(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, ___frontier_alt_26880_nnz_count_26884_local_34375, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                ___frontier_alt_26880_nnz_count_26884_local_34375 = glam_release!(___frontier_alt_26880_nnz_count_26884_local_34375, glam_args)
                _frontier_use_dense_26885 = glam_release!(_frontier_use_dense_26885, glam_args)
                __frontier_alt_26880_stored_26891 = glam_nnz(_frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, 0)
                __frontier_alt_26880_stored_26892 = glam_nnz(_frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, 1)
                __frontier_alt_26880_size_26893 = glam_size(_frontier_alt_26880, 0)
                __frontier_alt_26880_size_26894 = glam_size(_frontier_alt_26880, 1)
                _frontier_use_dense_26885 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_26895 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_to_sparse_26895, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ad4ab918520d41a49841333d522c07a2(__frontier_alt_26880_stored_26891, __frontier_alt_26880_stored_26892, __frontier_alt_26880_size_26893, __frontier_alt_26880_size_26894, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_26885, _frontier_to_sparse_26895)
                __frontier_alt_26880_size_26893 = glam_release!(__frontier_alt_26880_size_26893, glam_args)
                __frontier_alt_26880_size_26894 = glam_release!(__frontier_alt_26880_size_26894, glam_args)
                __frontier_alt_26880_stored_26891 = glam_release!(__frontier_alt_26880_stored_26891, glam_args)
                __frontier_alt_26880_stored_26892 = glam_release!(__frontier_alt_26880_stored_26892, glam_args)
                if _frontier_to_sparse_26895[]
                    _frontier_to_sparse_26895 = glam_release!(_frontier_to_sparse_26895, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8578d07014464fef994edc6ca04e869f(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
                else
                    _frontier_to_sparse_26895 = glam_release!(_frontier_to_sparse_26895, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1), ))
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8578d07014464fef994edc6ca04e869f(__frontier_26856_alt_26944, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_26856_alt_26944, 0), finch_size(__frontier_26856_alt_26944, 1))
            end
        else
            __frontier_26856_stored_26888 = glam_dimension_size(_frontier_26856, 0)
            __frontier_26856_stored_26889 = glam_dimension_size(_frontier_26856, 1)
            _frontier_est_26890 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_26885 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b43f7a676b174fabadc405bfc055c6be(__frontier_26856_stored_26888, __frontier_26856_stored_26889, __frontier_alt_26880_size_26886, __frontier_alt_26880_size_26887, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_26890, _frontier_use_dense_26885)
            __frontier_26856_stored_26888 = glam_release!(__frontier_26856_stored_26888, glam_args)
            __frontier_26856_stored_26889 = glam_release!(__frontier_26856_stored_26889, glam_args)
            __frontier_alt_26880_size_26886 = glam_release!(__frontier_alt_26880_size_26886, glam_args)
            __frontier_alt_26880_size_26887 = glam_release!(__frontier_alt_26880_size_26887, glam_args)
            _frontier_est_26890 = glam_release!(_frontier_est_26890, glam_args)
            if _frontier_use_dense_26885[]
                __frontier_alt_26880_nnz_count_26884 = glam_release!(__frontier_alt_26880_nnz_count_26884, glam_args)
                _frontier_alt_26880 = glam_release!(_frontier_alt_26880, glam_args)
                _frontier_alt_26880 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_26856, 0), finch_size(_frontier_26856, 1), ))
                __frontier_alt_26880_nnz_count_26884 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_26880_nnz_count_26884_local_34819 = Finch.Scalar{0, Int64}(0)
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_26880_nnz_count_26884, ) = kernel_4f197a9814a44ca18835d48bf07c8912(_frontier_26856, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, ___frontier_alt_26880_nnz_count_26884_local_34819, finch_size(_frontier_26856, 0), finch_size(_frontier_26856, 1))
                ___frontier_alt_26880_nnz_count_26884_local_34819 = glam_release!(___frontier_alt_26880_nnz_count_26884_local_34819, glam_args)
                _frontier_use_dense_26885 = glam_release!(_frontier_use_dense_26885, glam_args)
                __frontier_alt_26880_stored_26891 = glam_nnz(_frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, 0)
                __frontier_alt_26880_stored_26892 = glam_nnz(_frontier_alt_26880, __frontier_alt_26880_nnz_count_26884, 1)
                __frontier_alt_26880_size_26893 = glam_size(_frontier_alt_26880, 0)
                __frontier_alt_26880_size_26894 = glam_size(_frontier_alt_26880, 1)
                _frontier_use_dense_26885 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_26895 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_to_sparse_26895, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ad4ab918520d41a49841333d522c07a2(__frontier_alt_26880_stored_26891, __frontier_alt_26880_stored_26892, __frontier_alt_26880_size_26893, __frontier_alt_26880_size_26894, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_26885, _frontier_to_sparse_26895)
                __frontier_alt_26880_size_26893 = glam_release!(__frontier_alt_26880_size_26893, glam_args)
                __frontier_alt_26880_size_26894 = glam_release!(__frontier_alt_26880_size_26894, glam_args)
                __frontier_alt_26880_stored_26891 = glam_release!(__frontier_alt_26880_stored_26891, glam_args)
                __frontier_alt_26880_stored_26892 = glam_release!(__frontier_alt_26880_stored_26892, glam_args)
                if _frontier_to_sparse_26895[]
                    _frontier_to_sparse_26895 = glam_release!(_frontier_to_sparse_26895, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1), ))
                    (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_600a2bc8707047a9840ced2a403e7f58(_frontier_alt_26880, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1))
                else
                    _frontier_to_sparse_26895 = glam_release!(_frontier_to_sparse_26895, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_26856, 0), finch_size(_frontier_26856, 1), ))
                (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_748442a87fae4f41906d97d941e8ac59(_frontier_26856, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_alt_26880, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_26856, 0), finch_size(_frontier_26856, 1))
            end
        end
        _frontier_in_dense_26883 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _frontier_use_dense_26885, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_92d936217a6a4516b7b856b4a05cf3f6(_frontier_use_dense_26885, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_26883)
        if _frontier_use_dense_26885[]
            _frontier_use_dense_26885 = glam_release!(_frontier_use_dense_26885, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35172 = Finch.Scalar{false, Bool}(false)
            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_c9eab7dd8bb44959a07dfccc75fecd14(_frontier_alt_26880, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35172, finch_size(_frontier_alt_26880, 0), finch_size(_frontier_alt_26880, 1))
            _nonempty_local_35172 = glam_release!(_nonempty_local_35172, glam_args)
        else
            _frontier_use_dense_26885 = glam_release!(_frontier_use_dense_26885, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35262 = Finch.Scalar{false, Bool}(false)
            (__G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_b6165073cccc42a8b244779ddd9fde7e(frontier, __G_T_26867_stored_26875, __G_T_26867_stored_26972, __G_T_26867_stored_27002, __G_T_26867_stored_27032, __G_T_26867_stored_27063, __frontier_26856_alt_26944, __frontier_26856_in_dense_26947, _G_T_26867, _G_stored_26872, _G_stored_26956, _G_stored_26986, _G_stored_27016, _G_stored_27047, _frontier_26856, _frontier_alt_26880, _frontier_in_dense_26883, _unvisited_alt_26896, _unvisited_in_dense_26899, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35262, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_35262 = glam_release!(_nonempty_local_35262, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_26856_alt_26944_nnz_count_26948 = glam_release!(___frontier_26856_alt_26944_nnz_count_26948, glam_args)
    __G_T_26867_stored_26875 = glam_release!(__G_T_26867_stored_26875, glam_args)
    __G_T_26867_stored_26972 = glam_release!(__G_T_26867_stored_26972, glam_args)
    __G_T_26867_stored_27002 = glam_release!(__G_T_26867_stored_27002, glam_args)
    __G_T_26867_stored_27032 = glam_release!(__G_T_26867_stored_27032, glam_args)
    __G_T_26867_stored_27063 = glam_release!(__G_T_26867_stored_27063, glam_args)
    __frontier_26856_alt_26944 = glam_release!(__frontier_26856_alt_26944, glam_args)
    __frontier_alt_26880_nnz_count_26884 = glam_release!(__frontier_alt_26880_nnz_count_26884, glam_args)
    _G_T_26867 = glam_release!(_G_T_26867, glam_args)
    _G_stored_26872 = glam_release!(_G_stored_26872, glam_args)
    _G_stored_26956 = glam_release!(_G_stored_26956, glam_args)
    _G_stored_26986 = glam_release!(_G_stored_26986, glam_args)
    _G_stored_27016 = glam_release!(_G_stored_27016, glam_args)
    _G_stored_27047 = glam_release!(_G_stored_27047, glam_args)
    _frontier_26856 = glam_release!(_frontier_26856, glam_args)
    _frontier_alt_26880 = glam_release!(_frontier_alt_26880, glam_args)
    _unvisited_alt_26896 = glam_release!(_unvisited_alt_26896, glam_args)
    _unvisited_nnz_count_26900 = glam_release!(_unvisited_nnz_count_26900, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_26883[]
        _frontier_in_dense_26883 = glam_release!(_frontier_in_dense_26883, glam_args)
    else
        _frontier_in_dense_26883 = glam_release!(_frontier_in_dense_26883, glam_args)
    end
    _unvisited_in_alt_26943 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_26856_in_dense_26947, _unvisited_in_alt_26943, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_1ada8f94e09a485fa6acfebb1cb6cb82(_unvisited_in_dense_26899, __frontier_26856_in_dense_26947, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_26943)
    _unvisited_in_dense_26899 = glam_release!(_unvisited_in_dense_26899, glam_args)
    if _unvisited_in_alt_26943[]
        _unvisited_in_alt_26943 = glam_release!(_unvisited_in_alt_26943, glam_args)
    else
        _unvisited_in_alt_26943 = glam_release!(_unvisited_in_alt_26943, glam_args)
    end
    if __frontier_26856_in_dense_26947[]
        __frontier_26856_in_dense_26947 = glam_release!(__frontier_26856_in_dense_26947, glam_args)
    else
        __frontier_26856_in_dense_26947 = glam_release!(__frontier_26856_in_dense_26947, glam_args)
    end
    _condition_26864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_26864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a76ac3b671e74a728be75af14b4d8c02(bc_update, d, G, H, W, nS0, paths, upd, _condition_26864, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_27072 = glam_size(W, 0)
    _init_arg_27073 = glam_size(W, 1)
    _W_alt_27071 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27072[]) * Int(_init_arg_27073[]))), Int(_init_arg_27073[])), Int(_init_arg_27072[])))
    _init_arg_27072 = glam_release!(_init_arg_27072, glam_args)
    _init_arg_27073 = glam_release!(_init_arg_27073, glam_args)
    __W_alt_27071_nnz_count_27075 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_27071_nnz_count_27075 = glam_release!(__W_alt_27071_nnz_count_27075, glam_args)
    _W_in_dense_27074 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_27071, _W_in_dense_27074, _condition_26864, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_df8c7878cdb14264b50eaca104417022(_W_alt_27071, _condition_26864, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_27074)
    _init_arg_27088 = glam_size(upd, 0)
    _init_arg_27089 = glam_size(upd, 1)
    _upd_alt_27087 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_27088[]) * Int(_init_arg_27089[]))), Int(_init_arg_27089[])), Int(_init_arg_27088[])))
    _init_arg_27088 = glam_release!(_init_arg_27088, glam_args)
    _init_arg_27089 = glam_release!(_init_arg_27089, glam_args)
    __upd_alt_27087_nnz_count_27091 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_27087_nnz_count_27091 = glam_release!(__upd_alt_27087_nnz_count_27091, glam_args)
    _upd_in_dense_27090 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_27071, _W_in_dense_27074, _condition_26864, _upd_alt_27087, _upd_in_dense_27090, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_6cb4ff19f67c4b4caf650b972e9c35c4(_W_alt_27071, _W_in_dense_27074, _condition_26864, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27090)
    while _condition_26864[]
        _condition_26864 = glam_release!(_condition_26864, glam_args)
        _H_size_26851 = glam_size(H, 1)
        _W_in_dense_27074 = glam_release!(_W_in_dense_27074, glam_args)
        _upd_in_dense_27090 = glam_release!(_upd_in_dense_27090, glam_args)
        _H_size_26852 = glam_size(H, 2)
        _H_slice_26850 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_26852[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_26851[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_26851[])))
        _init_arg_26865 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_26865_local_35462 = Finch.Scalar{0, Int64}(0)
        (_H_size_26851, _H_size_26852, _H_slice_26850, _W_alt_27071, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_322c6cdc0e314c358f652feb24dbcbaf(d, _H_slice_26850, H, _H_size_26851, _H_size_26852, _W_alt_27071, _upd_alt_27087, G, W, bc_update, nS0, paths, upd, _init_arg_26865, __init_arg_26865_local_35462, finch_size(H, 1), finch_size(H, 2))
        __init_arg_26865_local_35462 = glam_release!(__init_arg_26865_local_35462, glam_args)
        _init_arg_26865 = glam_release!(_init_arg_26865, glam_args)
        __W_alt_27071_size_27077 = glam_size(_W_alt_27071, 0)
        __W_alt_27071_size_27078 = glam_size(_W_alt_27071, 1)
        __H_slice_26850_stored_27079 = glam_dimension_size(_H_slice_26850, 0)
        __H_slice_26850_stored_27080 = glam_dimension_size(_H_slice_26850, 1)
        _W_est_27081 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_27076 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_26851, _H_size_26852, _H_slice_26850, _W_alt_27071, _W_use_dense_27076, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_8b224c916b0241abb920c0f01f93904b(__H_slice_26850_stored_27079, __H_slice_26850_stored_27080, __W_alt_27071_size_27077, __W_alt_27071_size_27078, _H_size_26851, _H_size_26852, _H_slice_26850, _W_alt_27071, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _W_est_27081, _W_use_dense_27076)
        __H_slice_26850_stored_27079 = glam_release!(__H_slice_26850_stored_27079, glam_args)
        __H_slice_26850_stored_27080 = glam_release!(__H_slice_26850_stored_27080, glam_args)
        __W_alt_27071_size_27077 = glam_release!(__W_alt_27071_size_27077, glam_args)
        __W_alt_27071_size_27078 = glam_release!(__W_alt_27071_size_27078, glam_args)
        _W_est_27081 = glam_release!(_W_est_27081, glam_args)
        if _W_use_dense_27076[]
            _W_alt_27071 = glam_release!(_W_alt_27071, glam_args)
            _W_alt_27071 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_26850, 0), finch_size(_H_slice_26850, 1), ))
            __W_alt_27071_nnz_count_27075 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_27071_nnz_count_27075_local_35571 = Finch.Scalar{0, Int64}(0)
            (_H_size_26851, _H_size_26852, _W_alt_27071, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_27071_nnz_count_27075, ) = kernel_e1ab8425d6a24decaed7b5302152cdc3(_H_slice_26850, bc_update, paths, _H_size_26851, _H_size_26852, _upd_alt_27087, G, H, W, d, nS0, upd, _W_alt_27071, __W_alt_27071_nnz_count_27075, ___W_alt_27071_nnz_count_27075_local_35571, finch_size(_H_slice_26850, 0), finch_size(_H_slice_26850, 1))
            ___W_alt_27071_nnz_count_27075_local_35571 = glam_release!(___W_alt_27071_nnz_count_27075_local_35571, glam_args)
            _H_slice_26850 = glam_release!(_H_slice_26850, glam_args)
            _W_use_dense_27076 = glam_release!(_W_use_dense_27076, glam_args)
            __W_alt_27071_stored_27082 = glam_nnz(_W_alt_27071, __W_alt_27071_nnz_count_27075, 0)
            __W_alt_27071_stored_27083 = glam_nnz(_W_alt_27071, __W_alt_27071_nnz_count_27075, 1)
            __W_alt_27071_nnz_count_27075 = glam_release!(__W_alt_27071_nnz_count_27075, glam_args)
            __W_alt_27071_size_27084 = glam_size(_W_alt_27071, 0)
            __W_alt_27071_size_27085 = glam_size(_W_alt_27071, 1)
            _W_use_dense_27076 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_27086 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_26851, _H_size_26852, _W_alt_27071, _W_to_sparse_27086, _W_use_dense_27076, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_06527819e76441d5851e167bdd6be190(__W_alt_27071_stored_27082, __W_alt_27071_stored_27083, __W_alt_27071_size_27084, __W_alt_27071_size_27085, _H_size_26851, _H_size_26852, _W_alt_27071, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_27076, _W_to_sparse_27086)
            __W_alt_27071_size_27084 = glam_release!(__W_alt_27071_size_27084, glam_args)
            __W_alt_27071_size_27085 = glam_release!(__W_alt_27071_size_27085, glam_args)
            __W_alt_27071_stored_27082 = glam_release!(__W_alt_27071_stored_27082, glam_args)
            __W_alt_27071_stored_27083 = glam_release!(__W_alt_27071_stored_27083, glam_args)
            if _W_to_sparse_27086[]
                _W_to_sparse_27086 = glam_release!(_W_to_sparse_27086, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_27071, 0), finch_size(_W_alt_27071, 1), ))
                (_H_size_26851, _H_size_26852, _W_alt_27071, _W_use_dense_27076, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_894abe43bc3f4809ae30af710ab69eea(_W_alt_27071, _H_size_26851, _H_size_26852, _W_use_dense_27076, _upd_alt_27087, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_27071, 0), finch_size(_W_alt_27071, 1))
            else
                _W_to_sparse_27086 = glam_release!(_W_to_sparse_27086, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_26850, 0), finch_size(_H_slice_26850, 1), ))
            (_H_size_26851, _H_size_26852, _W_alt_27071, _W_use_dense_27076, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f100664fcda248049a53082fd24660ea(_H_slice_26850, bc_update, paths, _H_size_26851, _H_size_26852, _W_alt_27071, _W_use_dense_27076, _upd_alt_27087, G, H, d, nS0, upd, W, finch_size(_H_slice_26850, 0), finch_size(_H_slice_26850, 1))
            _H_slice_26850 = glam_release!(_H_slice_26850, glam_args)
        end
        _W_in_dense_27074 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_26851, _H_size_26852, _W_alt_27071, _W_in_dense_27074, _W_use_dense_27076, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fb27f0d29c084c7dab6c3faf332a6554(_W_use_dense_27076, _H_size_26851, _H_size_26852, _W_alt_27071, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_27074)
        _H_slice_26853 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_26852[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_26851[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_26851[])))
        _H_size_26851 = glam_release!(_H_size_26851, glam_args)
        _H_size_26852 = glam_release!(_H_size_26852, glam_args)
        _init_arg_26866 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_26866_local_35815 = Finch.Scalar{0, Int64}(0)
        (_H_slice_26853, _W_alt_27071, _W_in_dense_27074, _W_use_dense_27076, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4e1b899ad2324c19a4f451a978b992e6(d, _H_slice_26853, H, _W_alt_27071, _W_in_dense_27074, _W_use_dense_27076, _upd_alt_27087, G, W, bc_update, nS0, paths, upd, _init_arg_26866, __init_arg_26866_local_35815, finch_size(H, 1), finch_size(H, 2))
        __init_arg_26866_local_35815 = glam_release!(__init_arg_26866_local_35815, glam_args)
        _init_arg_26866 = glam_release!(_init_arg_26866, glam_args)
        if _W_use_dense_27076[]
            _W_use_dense_27076 = glam_release!(_W_use_dense_27076, glam_args)
            __upd_alt_27087_size_27093 = glam_size(_upd_alt_27087, 0)
            __upd_alt_27087_size_27094 = glam_size(_upd_alt_27087, 1)
            __H_slice_26853_stored_27095 = glam_dimension_size(_H_slice_26853, 0)
            __H_slice_26853_stored_27096 = glam_dimension_size(_H_slice_26853, 1)
            _upd_est_27097 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_27092 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_26853, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_use_dense_27092, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fb85961553d142eba7215427bc9539e8(__H_slice_26853_stored_27095, __H_slice_26853_stored_27096, __upd_alt_27087_size_27093, __upd_alt_27087_size_27094, _H_slice_26853, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_27097, _upd_use_dense_27092)
            __H_slice_26853_stored_27095 = glam_release!(__H_slice_26853_stored_27095, glam_args)
            __H_slice_26853_stored_27096 = glam_release!(__H_slice_26853_stored_27096, glam_args)
            __upd_alt_27087_size_27093 = glam_release!(__upd_alt_27087_size_27093, glam_args)
            __upd_alt_27087_size_27094 = glam_release!(__upd_alt_27087_size_27094, glam_args)
            _upd_est_27097 = glam_release!(_upd_est_27097, glam_args)
            if _upd_use_dense_27092[]
                _upd_alt_27087 = glam_release!(_upd_alt_27087, glam_args)
                _upd_alt_27087 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_26853, 0), finch_size(_H_slice_26853, 1), ))
                __upd_alt_27087_nnz_count_27091 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_27087_nnz_count_27091_local_35923 = Finch.Scalar{0, Int64}(0)
                (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_27087_nnz_count_27091, ) = kernel_600b4a3ac6fb4c54b9ea588e2ac7d8f1(_H_slice_26853, G, _W_alt_27071, _W_in_dense_27074, H, W, bc_update, d, nS0, paths, upd, _upd_alt_27087, __upd_alt_27087_nnz_count_27091, ___upd_alt_27087_nnz_count_27091_local_35923, finch_size(_H_slice_26853, 0), finch_size(_H_slice_26853, 1), finch_size(G, 1))
                ___upd_alt_27087_nnz_count_27091_local_35923 = glam_release!(___upd_alt_27087_nnz_count_27091_local_35923, glam_args)
                _H_slice_26853 = glam_release!(_H_slice_26853, glam_args)
                _upd_use_dense_27092 = glam_release!(_upd_use_dense_27092, glam_args)
                __upd_alt_27087_stored_27098 = glam_nnz(_upd_alt_27087, __upd_alt_27087_nnz_count_27091, 0)
                __upd_alt_27087_stored_27099 = glam_nnz(_upd_alt_27087, __upd_alt_27087_nnz_count_27091, 1)
                __upd_alt_27087_nnz_count_27091 = glam_release!(__upd_alt_27087_nnz_count_27091, glam_args)
                __upd_alt_27087_size_27100 = glam_size(_upd_alt_27087, 0)
                __upd_alt_27087_size_27101 = glam_size(_upd_alt_27087, 1)
                _upd_use_dense_27092 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_27102 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_to_sparse_27102, _upd_use_dense_27092, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_acdc70d584e24667becdc796e57b69ba(__upd_alt_27087_stored_27098, __upd_alt_27087_stored_27099, __upd_alt_27087_size_27100, __upd_alt_27087_size_27101, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_27092, _upd_to_sparse_27102)
                __upd_alt_27087_size_27100 = glam_release!(__upd_alt_27087_size_27100, glam_args)
                __upd_alt_27087_size_27101 = glam_release!(__upd_alt_27087_size_27101, glam_args)
                __upd_alt_27087_stored_27098 = glam_release!(__upd_alt_27087_stored_27098, glam_args)
                __upd_alt_27087_stored_27099 = glam_release!(__upd_alt_27087_stored_27099, glam_args)
                if _upd_to_sparse_27102[]
                    _upd_to_sparse_27102 = glam_release!(_upd_to_sparse_27102, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_27087, 0), finch_size(_upd_alt_27087, 1), ))
                    (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_use_dense_27092, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a401cbd015dd46daab7616476d78a1fc(_upd_alt_27087, _W_alt_27071, _W_in_dense_27074, _upd_use_dense_27092, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_27087, 0), finch_size(_upd_alt_27087, 1))
                else
                    _upd_to_sparse_27102 = glam_release!(_upd_to_sparse_27102, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_26853, 0), finch_size(_H_slice_26853, 1), ))
                (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_use_dense_27092, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_263cc17d978143dea67622d337940043(_H_slice_26853, G, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_use_dense_27092, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_26853, 0), finch_size(_H_slice_26853, 1), finch_size(G, 1))
                _H_slice_26853 = glam_release!(_H_slice_26853, glam_args)
            end
            _upd_in_dense_27090 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_in_dense_27090, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c0453a325d8f41e9bdda7938922f6d52(_upd_use_dense_27092, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27090)
            _upd_use_dense_27092 = glam_release!(_upd_use_dense_27092, glam_args)
        else
            _W_use_dense_27076 = glam_release!(_W_use_dense_27076, glam_args)
            __upd_alt_27087_size_27104 = glam_size(_upd_alt_27087, 0)
            __upd_alt_27087_size_27105 = glam_size(_upd_alt_27087, 1)
            __H_slice_26853_stored_27106 = glam_dimension_size(_H_slice_26853, 0)
            __H_slice_26853_stored_27107 = glam_dimension_size(_H_slice_26853, 1)
            _upd_est_27108 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_27103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_26853, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_use_dense_27103, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_fb85961553d142eba7215427bc9539e8(__H_slice_26853_stored_27106, __H_slice_26853_stored_27107, __upd_alt_27087_size_27104, __upd_alt_27087_size_27105, _H_slice_26853, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_27108, _upd_use_dense_27103)
            __H_slice_26853_stored_27106 = glam_release!(__H_slice_26853_stored_27106, glam_args)
            __H_slice_26853_stored_27107 = glam_release!(__H_slice_26853_stored_27107, glam_args)
            __upd_alt_27087_size_27104 = glam_release!(__upd_alt_27087_size_27104, glam_args)
            __upd_alt_27087_size_27105 = glam_release!(__upd_alt_27087_size_27105, glam_args)
            _upd_est_27108 = glam_release!(_upd_est_27108, glam_args)
            if _upd_use_dense_27103[]
                _upd_alt_27087 = glam_release!(_upd_alt_27087, glam_args)
                _upd_alt_27087 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_26853, 0), finch_size(_H_slice_26853, 1), ))
                __upd_alt_27087_nnz_count_27091 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_27087_nnz_count_27091_local_36216 = Finch.Scalar{0, Int64}(0)
                (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_27087_nnz_count_27091, ) = kernel_d7db388512dd42a7bdb70013c08c7f41(_H_slice_26853, G, W, _W_alt_27071, _W_in_dense_27074, H, bc_update, d, nS0, paths, upd, _upd_alt_27087, __upd_alt_27087_nnz_count_27091, ___upd_alt_27087_nnz_count_27091_local_36216, finch_size(_H_slice_26853, 0), finch_size(_H_slice_26853, 1), finch_size(G, 1))
                ___upd_alt_27087_nnz_count_27091_local_36216 = glam_release!(___upd_alt_27087_nnz_count_27091_local_36216, glam_args)
                _H_slice_26853 = glam_release!(_H_slice_26853, glam_args)
                _upd_use_dense_27103 = glam_release!(_upd_use_dense_27103, glam_args)
                __upd_alt_27087_stored_27109 = glam_nnz(_upd_alt_27087, __upd_alt_27087_nnz_count_27091, 0)
                __upd_alt_27087_stored_27110 = glam_nnz(_upd_alt_27087, __upd_alt_27087_nnz_count_27091, 1)
                __upd_alt_27087_nnz_count_27091 = glam_release!(__upd_alt_27087_nnz_count_27091, glam_args)
                __upd_alt_27087_size_27111 = glam_size(_upd_alt_27087, 0)
                __upd_alt_27087_size_27112 = glam_size(_upd_alt_27087, 1)
                _upd_use_dense_27103 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_27113 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_to_sparse_27113, _upd_use_dense_27103, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_acdc70d584e24667becdc796e57b69ba(__upd_alt_27087_stored_27109, __upd_alt_27087_stored_27110, __upd_alt_27087_size_27111, __upd_alt_27087_size_27112, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_27103, _upd_to_sparse_27113)
                __upd_alt_27087_size_27111 = glam_release!(__upd_alt_27087_size_27111, glam_args)
                __upd_alt_27087_size_27112 = glam_release!(__upd_alt_27087_size_27112, glam_args)
                __upd_alt_27087_stored_27109 = glam_release!(__upd_alt_27087_stored_27109, glam_args)
                __upd_alt_27087_stored_27110 = glam_release!(__upd_alt_27087_stored_27110, glam_args)
                if _upd_to_sparse_27113[]
                    _upd_to_sparse_27113 = glam_release!(_upd_to_sparse_27113, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_27087, 0), finch_size(_upd_alt_27087, 1), ))
                    (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_use_dense_27103, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a401cbd015dd46daab7616476d78a1fc(_upd_alt_27087, _W_alt_27071, _W_in_dense_27074, _upd_use_dense_27103, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_27087, 0), finch_size(_upd_alt_27087, 1))
                else
                    _upd_to_sparse_27113 = glam_release!(_upd_to_sparse_27113, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_26853, 0), finch_size(_H_slice_26853, 1), ))
                (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_use_dense_27103, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_466eac7156f347dfa379de5279ecf948(_H_slice_26853, G, W, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_use_dense_27103, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_26853, 0), finch_size(_H_slice_26853, 1), finch_size(G, 1))
                _H_slice_26853 = glam_release!(_H_slice_26853, glam_args)
            end
            _upd_in_dense_27090 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_in_dense_27090, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_c0453a325d8f41e9bdda7938922f6d52(_upd_use_dense_27103, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_27090)
            _upd_use_dense_27103 = glam_release!(_upd_use_dense_27103, glam_args)
        end
        if _upd_in_dense_27090[]
            (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_in_dense_27090, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_b67cc600af24415f8540c553ee83bdef(bc_update, _upd_alt_27087, paths, _W_alt_27071, _W_in_dense_27074, _upd_in_dense_27090, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_in_dense_27090, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_54ebcd9793304a6fbafade0339ea10bb(bc_update, upd, paths, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_in_dense_27090, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_26861 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_26864 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_27071, _W_in_dense_27074, _condition_26864, _upd_alt_27087, _upd_in_dense_27090, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_01a288696ea14a949c2b83d9f0cb7bce(d, _W_alt_27071, _W_in_dense_27074, _upd_alt_27087, _upd_in_dense_27090, G, H, W, bc_update, nS0, paths, upd, _d_26861, _condition_26864)
    end
    _condition_26864 = glam_release!(_condition_26864, glam_args)
    _W_alt_27071 = glam_release!(_W_alt_27071, glam_args)
    _upd_alt_27087 = glam_release!(_upd_alt_27087, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_27074[]
        _W_in_dense_27074 = glam_release!(_W_in_dense_27074, glam_args)
    else
        _W_in_dense_27074 = glam_release!(_W_in_dense_27074, glam_args)
    end
    if _upd_in_dense_27090[]
        _upd_in_dense_27090 = glam_release!(_upd_in_dense_27090, glam_args)
    else
        _upd_in_dense_27090 = glam_release!(_upd_in_dense_27090, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_26859 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_36550 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_87b228e2183544c081fa254db67a7d5f(bc_update, nS0, centrality, _centrality_26859, _nS0_local_36550, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_36550 = glam_release!(_nS0_local_36550, glam_args)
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
