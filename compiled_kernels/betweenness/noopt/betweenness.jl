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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_nnz_count#30778 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#30778_local#30979 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, #unvisited_nnz_count#30778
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
# arguments: #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#30747, #frontier_alt#30758, #frontier_in_dense#30761, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dcb7d64f25d14d67b0563628c638e811(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := false
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 2
# arguments: #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #frontier#30747, #frontier_alt#30758, #frontier_in_dense#30761, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e95c8b8ae06d4676bf1d80b88f44aa04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15[] := true
        return v0,v1,v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 3
# arguments: ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #frontier#30747, #frontier_alt#30758, #frontier_in_dense#30761, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_213bddf73aa3498e9d3920195855ac84(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17[] := false
        return v0,v17,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 4
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_in_dense#30761, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
    Finch.@finch_kernel function kernel_442181ea1afc47abab6f36d763217a8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v0[] += 1
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v16,v17,v18,v19
    end
end)

# block kernel 5
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30754 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#30754_local#31281 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_ce284186ebdb4d83b61a30327e51a6ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0
        v20[] := v19[]
        for v46 = 1:v21
            for v47 = 1:v22
                v0[v47,v46] += v1[v47,v46]
            end
        end
        v20[] := (v2[] - 1)
        for v48 = 1:v21
            for v49 = 1:v22
                let v50 = v1[v49,v48]
                    if !isequal((v50 > 0.0),false)
                        v3[v49,v48,identity(v20[] + 1)] <<Finch.initwrite(false)>>= (v50 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v3,v13,v14,v2,v15,v16,v0,v17,v18
    end
end)

# block kernel 6
# arguments: #unvisited_stored#30782 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30783 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30780 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30781 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30784 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e1f877b075be43709b313df47228e8e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min((v0[] * v1[]),(v2[] * v3[]))
        v23[] := (v22[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 7
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30778 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#31494 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#31494_local#31564 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30778
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_9b679269af344d0ca5cb0316408f4e66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0
        for v46 = 1:v21
            for v47 = 1:v22
                v20[] += Finch.and(v0[v47,v46],!(isequal(v1[v47,v46],0.0)))
            end
        end
        v18[] += -(v20[])
        for v48 = 1:v21
            for v49 = 1:v22
                v0[v49,v48] &= isequal(v1[v49,v48],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v18
    end
end)

# block kernel 8
# arguments: #unvisited_stored#30785 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30786 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30787 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30788 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30789 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_to_sparse#30789, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cf8dc3f8ee4b4d98b40a239f787582f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v23,v22,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 9
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_2e4fe80bd4da46b08ce29803dbeea512(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v0[v45,v44]
                    if !isequal(v46,false)
                        v18[v45,v44] <<Finch.initwrite(false)>>= v46
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17
    end
end)

# block kernel 10
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_60ce2aef25b7429d858bb8fdca5fa365(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v1[v45,v44]
                    let v47 = v0[v45,v44]
                        if !isequal(Finch.and(v47,isequal(v46,0.0)),false)
                            v18[v45,v44] <<Finch.initwrite(false)>>= Finch.and(v47,isequal(v46,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17
    end
end)

# block kernel 11
# arguments: ##unvisited_alt#30774_stored#30792 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30774_stored#30793 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30790 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30791 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30794 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1f877b075be43709b313df47228e8e7

# block kernel 12
# arguments: #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30778 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#30778_local#31908 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30778
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_14bb8e214cfa4f568fa3dfb043d045a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= false
        v19 .= 0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v1[v46,v45]
                    let v48 = v0[v46,v45]
                        v17[v46,v45] <<Finch.initwrite(false)>>= Finch.and(v48,isequal(v47,0.0))
                        v19[] += !isequal(Finch.and(v48,isequal(v47,0.0)),false)
                    end
                end
            end
        end
        v18 .= 0
        v18[] := v19[]
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v17,v16,v18
    end
end)

# block kernel 13
# arguments: #unvisited_stored#30795 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30796 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30797 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30798 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30799 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_to_sparse#30799, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_cf8dc3f8ee4b4d98b40a239f787582f8

# block kernel 14
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2e4fe80bd4da46b08ce29803dbeea512

# block kernel 15
# arguments: #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_b214473695b147bea2e43a48392de2c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 16
# arguments: #unvisited_use_dense#30779 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, #unvisited_use_dense#30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f5ab3ad1de864b59a60bdaba0c7ff7d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 17
# arguments: ##frontier_alt#30758_size#30830 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_stored#30831 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30758_size#30832 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#30833 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_size#30828 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30747_alt#30822_size#30829 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_est#30836 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30747_use_dense#30827 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30827, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b71d371790d940aa9fc826e056ff813e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v4,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 18
# arguments: #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30747_alt#30822_nnz_count#30826 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#30747_alt#30822_nnz_count#30826_local#32265 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30747_alt#30822_nnz_count#30826
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_d30be24381724db4917b5d6ac4291816(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v18 .= 0.0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    if !isequal(v48,0.0)
                        for v49 = 1:v24
                            v18[v49,v46] += ((v48 * v1[v49,v47]) * v2[v49,v46])
                        end
                    end
                end
            end
        end
        v20 .= 0
        for v50 = 1:v21
            for v51 = 1:v24
                v20[] += !isequal(v18[v51,v50],0.0)
            end
        end
        v19 .= 0
        v19[] := v20[]
        return v18,v3,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16,v2,v17,v19
    end
end)

# block kernel 19
# arguments: ###frontier#30747_alt#30822_stored#30837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_stored#30838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_size#30839 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30747_alt#30822_size#30840 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30827 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_to_sparse#30841 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_to_sparse#30841, ##frontier#30747_use_dense#30827, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d54ed70d76ab4b8d990aef719f345b10(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 20
# arguments: ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30827 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30827, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a05273090ba04c63bb5d2c8d9021a01d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v19 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        v19[v46,v45] <<Finch.initwrite(0.0)>>= v47
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v19,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 21
# arguments: #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30827 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30827, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_9467438e71094e6cac156239f004040b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        for v48 = 1:v23
                            let v49 = v2[v48,v45]
                                let v50 = v1[v48,v46]
                                    if !isequal(((v47 * v50) * v49),0.0)
                                        v19[v48,v45] += ((v47 * v50) * v49)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v0,v9,v10,v1,v11,v12,v13,v14,v15,v16,v17,v2,v18
    end
end)

# block kernel 22
# arguments: ##frontier#30747_use_dense#30827 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_98a8c97f3dfc498188b2ba39cd371907(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v20,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 23
# arguments: ##frontier_alt#30758_size#30845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_alt#30774_size#30846 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30758_size#30847 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_size#30848 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30774_stored#30850 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_size#30843 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30747_alt#30822_size#30844 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_est#30851 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30747_use_dense#30842 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30842, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ef65f3dce29a4de1b9a3fc0fe63a501a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v4,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 24
# arguments: #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30747_alt#30822_nnz_count#30826 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#30747_alt#30822_nnz_count#30826_local#32696 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30747_alt#30822_nnz_count#30826
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_a2d11e131604451bb007cd4618cf8253(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v18 .= 0.0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    if !isequal(v48,0.0)
                        for v49 = 1:v24
                            v18[v49,v46] += ((v48 * v1[v49,v47]) * v2[Finch.follow(v49),v46])
                        end
                    end
                end
            end
        end
        v20 .= 0
        for v50 = 1:v21
            for v51 = 1:v24
                v20[] += !isequal(v18[v51,v50],0.0)
            end
        end
        v19 .= 0
        v19[] := v20[]
        return v18,v3,v4,v5,v6,v7,v0,v2,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19
    end
end)

# block kernel 25
# arguments: ###frontier#30747_alt#30822_stored#30852 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_stored#30853 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_size#30854 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30747_alt#30822_size#30855 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30842 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_to_sparse#30856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_to_sparse#30856, ##frontier#30747_use_dense#30842, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d54ed70d76ab4b8d990aef719f345b10

# block kernel 26
# arguments: ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30842 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30842, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a05273090ba04c63bb5d2c8d9021a01d

# block kernel 27
# arguments: #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30842 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30842, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_f2e4ed27869f497a9d3f3670472270d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        for v48 = 1:v23
                            let v49 = v2[Finch.follow(v48),v45]
                                let v50 = v1[v48,v46]
                                    if !isequal(((v47 * v50) * v49),0.0)
                                        v19[v48,v45] += ((v47 * v50) * v49)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v0,v2,v9,v1,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 28
# arguments: ##frontier#30747_use_dense#30842 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_98a8c97f3dfc498188b2ba39cd371907

# block kernel 29
# arguments: paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30754 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#30754_local#31353 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_48d3fc1bd8d24b3f97a8be68f841d056(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0
        v20[] := v19[]
        for v46 = 1:v21
            for v47 = 1:v22
                v0[v47,v46] += v1[v47,v46]
            end
        end
        v20[] := (v2[] - 1)
        for v48 = 1:v21
            for v49 = 1:v22
                let v50 = v1[v49,v48]
                    if !isequal((v50 > 0.0),false)
                        v3[v49,v48,identity(v20[] + 1)] <<Finch.initwrite(false)>>= (v50 > 0.0)
                    end
                end
            end
        end
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v3,v14,v15,v2,v1,v16,v0,v17,v18
    end
end)

# block kernel 30
# arguments: #unvisited_stored#30803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30804 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30801 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30802 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30805 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1f877b075be43709b313df47228e8e7

# block kernel 31
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_nnz_count#30778 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_nnz_delta#33114 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_delta#33114_local#33184 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30778
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_b348d5561d1a4307b97c818d4b45fcd7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0
        for v46 = 1:v21
            for v47 = 1:v22
                v20[] += Finch.and(v0[v47,v46],!(isequal(v1[v47,v46],0.0)))
            end
        end
        v18[] += -(v20[])
        for v48 = 1:v21
            for v49 = 1:v22
                v0[v49,v48] &= isequal(v1[v49,v48],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v1,v15,v16,v0,v17,v18
    end
end)

# block kernel 32
# arguments: #unvisited_stored#30806 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30807 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30808 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30809 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30810 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_to_sparse#30810, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_cf8dc3f8ee4b4d98b40a239f787582f8

# block kernel 33
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2e4fe80bd4da46b08ce29803dbeea512

# block kernel 34
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_9d95ffd0a13142878ef46749acde8bdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v44 = 1:v19
            for v45 = 1:v20
                let v46 = v1[v45,v44]
                    let v47 = v0[v45,v44]
                        if !isequal(Finch.and(v47,isequal(v46,0.0)),false)
                            v18[v45,v44] <<Finch.initwrite(false)>>= Finch.and(v47,isequal(v46,0.0))
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v1,v15,v16,v0,v17
    end
end)

# block kernel 35
# arguments: ##unvisited_alt#30774_stored#30813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30774_stored#30814 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30811 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30812 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_est#30815 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_e1f877b075be43709b313df47228e8e7

# block kernel 36
# arguments: #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #unvisited_nnz_count#30778 :: FiberTensorFType(ElementLevelFType(fv=0)), ##unvisited_nnz_count#30778_local#33528 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, #unvisited_nnz_count#30778
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_d177f44191534e60af2053f30e029428(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= false
        v19 .= 0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v1[v46,v45]
                    let v48 = v0[v46,v45]
                        v17[v46,v45] <<Finch.initwrite(false)>>= Finch.and(v48,isequal(v47,0.0))
                        v19[] += !isequal(Finch.and(v48,isequal(v47,0.0)),false)
                    end
                end
            end
        end
        v18 .= 0
        v18[] := v19[]
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v1,v14,v15,v17,v16,v18
    end
end)

# block kernel 37
# arguments: #unvisited_stored#30816 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30817 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_size#30818 :: FiberTensorFType(ElementLevelFType(fv=0)), #unvisited_size#30819 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_to_sparse#30820 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_to_sparse#30820, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_cf8dc3f8ee4b4d98b40a239f787582f8

# block kernel 38
# arguments: unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_2e4fe80bd4da46b08ce29803dbeea512

# block kernel 39
# arguments: #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_cb173bae094247f192580335ffcaf2b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v44 = 1:v19
            for v45 = 1:v20
                v0[v45,v44] &= isequal(v1[v45,v44],0.0)
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v1,v15,v16,v17,v18
    end
end)

# block kernel 40
# arguments: #unvisited_use_dense#30800 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, #unvisited_use_dense#30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_f5ab3ad1de864b59a60bdaba0c7ff7d9

# block kernel 41
# arguments: #frontier_stored#30860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_stored#30862 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30863 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_stored#30865 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_size#30858 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30747_alt#30822_size#30859 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_est#30866 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30747_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30857, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9fd735789add47f18329db38dfed1793(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v4,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 42
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30747_alt#30822_nnz_count#30826 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#30747_alt#30822_nnz_count#30826_local#33885 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30747_alt#30822_nnz_count#30826
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_900033bca262483aa0b40f886e59dafd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v18 .= 0.0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    if !isequal(v48,0.0)
                        for v49 = 1:v24
                            v18[v49,v46] += ((v48 * v1[v49,v47]) * v2[v49,v46])
                        end
                    end
                end
            end
        end
        v20 .= 0
        for v50 = 1:v21
            for v51 = 1:v24
                v20[] += !isequal(v18[v51,v50],0.0)
            end
        end
        v19 .= 0
        v19[] := v20[]
        return v18,v3,v4,v5,v6,v7,v8,v9,v10,v1,v11,v12,v13,v14,v0,v15,v16,v2,v17,v19
    end
end)

# block kernel 43
# arguments: ###frontier#30747_alt#30822_stored#30867 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_stored#30868 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_size#30869 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30747_alt#30822_size#30870 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_to_sparse#30871 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_to_sparse#30871, ##frontier#30747_use_dense#30857, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d54ed70d76ab4b8d990aef719f345b10

# block kernel 44
# arguments: ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30857, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a05273090ba04c63bb5d2c8d9021a01d

# block kernel 45
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30857, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_069003e8ad96463a9446397d1454f121(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        for v48 = 1:v23
                            let v49 = v2[v48,v45]
                                let v50 = v1[v48,v46]
                                    if !isequal(((v47 * v50) * v49),0.0)
                                        v19[v48,v45] += ((v47 * v50) * v49)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v1,v12,v13,v14,v15,v0,v16,v17,v2,v18
    end
end)

# block kernel 46
# arguments: ##frontier#30747_use_dense#30857 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_98a8c97f3dfc498188b2ba39cd371907

# block kernel 47
# arguments: #frontier_stored#30875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30774_size#30876 :: FiberTensorFType(ElementLevelFType(fv=0)), #frontier_stored#30877 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#30878 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##unvisited_alt#30774_stored#30880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_size#30873 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30747_alt#30822_size#30874 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_est#30881 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30747_use_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30872, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v26 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v27 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b702c2d4dccc497cb720258c12d172cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27)
        v26[] := min(((max(min(v0[],v1[]),1) * max(min(v2[],v3[]),1)) * max(min(v4[],v5[]),1)),(v6[] * v7[]))
        v27[] := (v26[] > (0.04 * (v6[] * v7[])))
        return v8,v27,v9,v10,v11,v4,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25
    end
end)

# block kernel 48
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ###frontier#30747_alt#30822_nnz_count#30826 :: FiberTensorFType(ElementLevelFType(fv=0)), ####frontier#30747_alt#30822_nnz_count#30826_local#34316 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ###frontier#30747_alt#30822_nnz_count#30826
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_02ac6465a04e47fbb111c3f077473052(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v18 .= 0.0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    if !isequal(v48,0.0)
                        for v49 = 1:v24
                            v18[v49,v46] += ((v48 * v1[v49,v47]) * v2[Finch.follow(v49),v46])
                        end
                    end
                end
            end
        end
        v20 .= 0
        for v50 = 1:v21
            for v51 = 1:v24
                v20[] += !isequal(v18[v51,v50],0.0)
            end
        end
        v19 .= 0
        v19[] := v20[]
        return v18,v3,v4,v5,v6,v7,v8,v2,v9,v1,v10,v11,v12,v13,v0,v14,v15,v16,v17,v19
    end
end)

# block kernel 49
# arguments: ###frontier#30747_alt#30822_stored#30882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_stored#30883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###frontier#30747_alt#30822_size#30884 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier#30747_alt#30822_size#30885 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_to_sparse#30886 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_to_sparse#30886, ##frontier#30747_use_dense#30872, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d54ed70d76ab4b8d990aef719f345b10

# block kernel 50
# arguments: ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30872, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_a05273090ba04c63bb5d2c8d9021a01d

# block kernel 51
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_use_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_use_dense#30872, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = 1
        v21 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_47f69bcf941049d09be36fc9408d9565(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v23)
        v19 .= 0.0
        for v45 = 1:v20
            for v46 = 1:v21
                let v47 = v0[v46,v45]
                    if !isequal(v47,0.0)
                        for v48 = 1:v23
                            let v49 = v2[Finch.follow(v48),v45]
                                let v50 = v1[v48,v46]
                                    if !isequal(((v47 * v50) * v49),0.0)
                                        v19[v48,v45] += ((v47 * v50) * v49)
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v9,v2,v10,v1,v11,v12,v13,v14,v0,v15,v16,v17,v18
    end
end)

# block kernel 52
# arguments: ##frontier#30747_use_dense#30872 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_98a8c97f3dfc498188b2ba39cd371907

# block kernel 53
# arguments: ##frontier#30747_stored#30766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30747_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30758_size#30764 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30758_size#30765 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d07bb383e7d348769902b7d67d5a0e77(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((max(v0[],1) * max(v1[],1)),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 54
# arguments: ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#30758_nnz_count#30762_local#34811 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_e18383c3f436463784979dbb764698bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0.0
        v21 .= 0
        for v47 = 1:v22
            for v48 = 1:v23
                let v49 = v0[v48,v47]
                    v19[v48,v47] <<Finch.initwrite(0.0)>>= v49
                    v21[] += !isequal(v49,0.0)
                end
            end
        end
        v20 .= 0
        v20[] := v21[]
        return v0,v1,v2,v3,v4,v5,v6,v19,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20
    end
end)

# block kernel 55
# arguments: ##frontier_alt#30758_stored#30769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30758_stored#30770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30758_size#30771 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30758_size#30772 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_to_sparse#30773, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fd342391847446e7bedb11105bd96e54(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v9,v10,v11,v25,v24,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 56
# arguments: ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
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
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_fef16282d4c042b18f5e32ee83cd7e88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    if !isequal(v48,0.0)
                        v20[v47,v46] <<Finch.initwrite(0.0)>>= v48
                    end
                end
            end
        end
        return v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v20,v16,v17,v18,v19
    end
end)

# block kernel 57
# arguments: ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fef16282d4c042b18f5e32ee83cd7e88

# block kernel 58
# arguments: ##frontier#30747_stored#30766 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier#30747_stored#30767 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30758_size#30764 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30758_size#30765 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_est#30768 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_d07bb383e7d348769902b7d67d5a0e77

# block kernel 59
# arguments: #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier_alt#30758_nnz_count#30762 :: FiberTensorFType(ElementLevelFType(fv=0)), ###frontier_alt#30758_nnz_count#30762_local#35175 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ##frontier_alt#30758_nnz_count#30762
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_a8ca75e70c9b45bdb63ea4913e850271(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0.0
        v21 .= 0
        for v47 = 1:v22
            for v48 = 1:v23
                let v49 = v0[v48,v47]
                    v19[v48,v47] <<Finch.initwrite(0.0)>>= v49
                    v21[] += !isequal(v49,0.0)
                end
            end
        end
        v20 .= 0
        v20[] := v21[]
        return v1,v2,v3,v4,v5,v6,v0,v19,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20
    end
end)

# block kernel 60
# arguments: ##frontier_alt#30758_stored#30769 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30758_stored#30770 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##frontier_alt#30758_size#30771 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier_alt#30758_size#30772 :: FiberTensorFType(ElementLevelFType(fv=0)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), #frontier_to_sparse#30773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_to_sparse#30773, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
# reuses kernel_fd342391847446e7bedb11105bd96e54

# block kernel 61
# arguments: #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_d37d5df0615f4c2d83b6fdb7b50226f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    if !isequal(v48,0.0)
                        v20[v47,v46] <<Finch.initwrite(0.0)>>= v48
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v20,v16,v17,v18,v19
    end
end)

# block kernel 62
# arguments: #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_8b99528634ba4259bd40eaaf8bc0fcf9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        for v46 = 1:v21
            for v47 = 1:v22
                let v48 = v0[v47,v46]
                    if !isequal(v48,0.0)
                        v20[v47,v46] <<Finch.initwrite(0.0)>>= v48
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v15,v20,v16,v17,v18,v19
    end
end)

# block kernel 63
# arguments: #frontier_use_dense#30763 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_in_dense#30761, #frontier_use_dense#30763, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a3bb29a9cdfd40a6b52ffa11830ee63e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v21,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 64
# arguments: #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35464 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_in_dense#30761, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_dfc9f17b9f5b404b81b0079a67eee852(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v48 = 1:v23
            for v49 = 1:v24
                v22[] |= (v0[v49,v48] > 0.0)
            end
        end
        v21 .= false
        v21[] := v22[]
        return v1,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21,v18,v19,v20
    end
end)

# block kernel 65
# arguments: frontier :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_alt#30822 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#30834 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30849 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30864 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#30879 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #frontier#30747 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #frontier_alt#30758 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #frontier_in_dense#30761 :: FiberTensorFType(ElementLevelFType(fv=False)), #unvisited_alt#30774 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), unvisited :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nonempty :: FiberTensorFType(ElementLevelFType(fv=False)), #nonempty_local#35538 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##frontier#30747_alt#30822, ##frontier#30747_in_dense#30825, #G_stored#30834, #G_stored#30849, #G_stored#30864, #G_stored#30879, #frontier#30747, #frontier_alt#30758, #frontier_in_dense#30761, #unvisited_alt#30774, #unvisited_in_dense#30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.SparseHashLevel{Int}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1), 1, 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(Int64[]), UInt8[], Int64[], Tuple{Int64,Int,UInt8}[], Int64[], zeros(Int, 1)))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Scalar{false, Bool}(false)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_6dbd0afccb594a6aad874dc0b8292903(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v22 .= false
        for v48 = 1:v23
            for v49 = 1:v24
                v22[] |= (v0[v49,v48] > 0.0)
            end
        end
        v21 .= false
        v21[] := v22[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v17,v21,v18,v19,v20
    end
end)

# block kernel 66
# arguments: #unvisited_in_dense#30777 :: FiberTensorFType(ElementLevelFType(fv=False)), ##frontier#30747_in_dense#30825 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #unvisited_in_alt#30821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##frontier#30747_in_dense#30825, #unvisited_in_alt#30821, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 67
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #condition#30755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#30755, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 68
# arguments: #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #condition#30755 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30887, #W_in_dense#30890, #condition#30755, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 69
# arguments: #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #condition#30755 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30906 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30887, #W_in_dense#30890, #condition#30755, #upd_alt#30903, #upd_in_dense#30906, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 70
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30741 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #H_size#30742 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30743 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30756 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#30756_local#35738 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#30742, #H_size#30743, #H_slice#30741, #W_alt#30887, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 71
# arguments: ##H_slice#30741_stored#30895 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30741_stored#30896 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30887_size#30893 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#30887_size#30894 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30742 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30743 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30741 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_est#30897 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #W_use_dense#30892 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30742, #H_size#30743, #H_slice#30741, #W_alt#30887, #W_use_dense#30892, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 72
# arguments: #H_slice#30741 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30742 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30743 :: FiberTensorFType(ElementLevelFType(fv=0)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##W_alt#30887_nnz_count#30891 :: FiberTensorFType(ElementLevelFType(fv=0)), ###W_alt#30887_nnz_count#30891_local#35847 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_size#30742, #H_size#30743, #W_alt#30887, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd, ##W_alt#30887_nnz_count#30891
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

# block kernel 73
# arguments: ##W_alt#30887_stored#30898 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30887_stored#30899 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##W_alt#30887_size#30900 :: FiberTensorFType(ElementLevelFType(fv=0)), ##W_alt#30887_size#30901 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30742 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30743 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30892 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_to_sparse#30902 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30742, #H_size#30743, #W_alt#30887, #W_to_sparse#30902, #W_use_dense#30892, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 74
# arguments: #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30742 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30743 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_use_dense#30892 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#30742, #H_size#30743, #W_alt#30887, #W_use_dense#30892, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 75
# arguments: #H_slice#30741 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #H_size#30742 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30743 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_use_dense#30892 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #H_size#30742, #H_size#30743, #W_alt#30887, #W_use_dense#30892, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 76
# arguments: #W_use_dense#30892 :: FiberTensorFType(ElementLevelFType(fv=False)), #H_size#30742 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_size#30743 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_size#30742, #H_size#30743, #W_alt#30887, #W_in_dense#30890, #W_use_dense#30892, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 77
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30744 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_use_dense#30892 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #init_arg#30757 :: FiberTensorFType(ElementLevelFType(fv=0)), ##init_arg#30757_local#36091 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #H_slice#30744, #W_alt#30887, #W_in_dense#30890, #W_use_dense#30892, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 78
# arguments: ##H_slice#30744_stored#30911 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30744_stored#30912 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30903_size#30909 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30903_size#30910 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30744 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#30913 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30744, #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_use_dense#30908, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 79
# arguments: #H_slice#30744 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#30903_nnz_count#30907 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#30903_nnz_count#30907_local#36199 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#30903_nnz_count#30907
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

# block kernel 80
# arguments: ##upd_alt#30903_stored#30914 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30903_stored#30915 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30903_size#30916 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30903_size#30917 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#30918 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_to_sparse#30918, #upd_use_dense#30908, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 81
# arguments: #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_use_dense#30908, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 82
# arguments: #H_slice#30744 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_use_dense#30908, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 83
# arguments: #upd_use_dense#30908 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30906 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_in_dense#30906, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 84
# arguments: ##H_slice#30744_stored#30922 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##H_slice#30744_stored#30923 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30903_size#30920 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30903_size#30921 :: FiberTensorFType(ElementLevelFType(fv=0)), #H_slice#30744 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_est#30924 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #upd_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #H_slice#30744, #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_use_dense#30919, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_ee7cec8ed11a4ac18c91cb2a500001ee

# block kernel 85
# arguments: #H_slice#30744 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), ##upd_alt#30903_nnz_count#30907 :: FiberTensorFType(ElementLevelFType(fv=0)), ###upd_alt#30903_nnz_count#30907_local#36492 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, G, H, W, bc_update, d, nS0, paths, upd, ##upd_alt#30903_nnz_count#30907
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

# block kernel 86
# arguments: ##upd_alt#30903_stored#30925 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30903_stored#30926 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##upd_alt#30903_size#30927 :: FiberTensorFType(ElementLevelFType(fv=0)), ##upd_alt#30903_size#30928 :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_to_sparse#30929 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_to_sparse#30929, #upd_use_dense#30919, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_344bd28822df46a5af5f6e5e94f5c5bb

# block kernel 87
# arguments: #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_use_dense#30919, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_7e3b898c31b04dfeb0bb7a1cf8f220ee

# block kernel 88
# arguments: #H_slice#30744 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False)), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_use_dense#30919, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 89
# arguments: #upd_use_dense#30919 :: FiberTensorFType(ElementLevelFType(fv=False)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30906 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_in_dense#30906, G, H, W, bc_update, d, nS0, paths, upd
# reuses kernel_358b3f19f0564710a34bf0cb45407920

# block kernel 90
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_in_dense#30906 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0))))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_in_dense#30906, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 91
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30906 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), d :: FiberTensorFType(ElementLevelFType(fv=0)), nS0 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #W_alt#30887, #W_in_dense#30890, #upd_alt#30903, #upd_in_dense#30906, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 92
# arguments: d :: FiberTensorFType(ElementLevelFType(fv=0)), #W_alt#30887 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #W_in_dense#30890 :: FiberTensorFType(ElementLevelFType(fv=False)), #upd_alt#30903 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), #upd_in_dense#30906 :: FiberTensorFType(ElementLevelFType(fv=False)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), H :: FiberTensorFType(SparseHashLevelFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False))))), W :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), paths :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), upd :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=0.0)))), #d#30752 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#30755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #W_alt#30887, #W_in_dense#30890, #condition#30755, #upd_alt#30903, #upd_in_dense#30906, G, H, W, bc_update, d, nS0, paths, upd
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

# block kernel 93
# arguments: bc_update :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=0.0)))), nS0 :: FiberTensorFType(ElementLevelFType(fv=0)), centrality :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #centrality#30750 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=0.0))), #nS0_local#36826 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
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
    local nS0, nG0, paths, H, unvisited, _unvisited_nnz_count_30778, bc_update, W, upd, frontier, d, nonempty, __unvisited_nnz_count_30778_local_30979, _init_arg_30748, _init_arg_30749, _frontier_30747, _init_arg_30759, _init_arg_30760, _frontier_alt_30758, __frontier_alt_30758_nnz_count_30762, _frontier_in_dense_30761, _init_arg_30775, _init_arg_30776, _unvisited_alt_30774, _unvisited_in_dense_30777, _init_arg_30823, _init_arg_30824, __frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _init_arg_30754, __init_arg_30754_local_31281, _unvisited_size_30780, _unvisited_size_30781, _unvisited_stored_30782, _unvisited_stored_30783, _unvisited_est_30784, _unvisited_use_dense_30779, _unvisited_nnz_delta_31494, __unvisited_nnz_delta_31494_local_31564, _unvisited_stored_30785, _unvisited_stored_30786, _unvisited_size_30787, _unvisited_size_30788, _unvisited_to_sparse_30789, _unvisited_size_30790, _unvisited_size_30791, __unvisited_alt_30774_stored_30792, __unvisited_alt_30774_stored_30793, _unvisited_est_30794, __unvisited_nnz_count_30778_local_31908, _unvisited_stored_30795, _unvisited_stored_30796, _unvisited_size_30797, _unvisited_size_30798, _unvisited_to_sparse_30799, ___frontier_30747_alt_30822_size_30828, ___frontier_30747_alt_30822_size_30829, __frontier_alt_30758_size_30830, _unvisited_stored_30831, __frontier_alt_30758_size_30832, _G_size_30833, _unvisited_stored_30835, __frontier_30747_est_30836, __frontier_30747_use_dense_30827, ____frontier_30747_alt_30822_nnz_count_30826_local_32265, ___frontier_30747_alt_30822_stored_30837, ___frontier_30747_alt_30822_stored_30838, ___frontier_30747_alt_30822_size_30839, ___frontier_30747_alt_30822_size_30840, __frontier_30747_to_sparse_30841, ___frontier_30747_alt_30822_size_30843, ___frontier_30747_alt_30822_size_30844, __frontier_alt_30758_size_30845, __unvisited_alt_30774_size_30846, __frontier_alt_30758_size_30847, _G_size_30848, __unvisited_alt_30774_stored_30850, __frontier_30747_est_30851, __frontier_30747_use_dense_30842, ____frontier_30747_alt_30822_nnz_count_30826_local_32696, ___frontier_30747_alt_30822_stored_30852, ___frontier_30747_alt_30822_stored_30853, ___frontier_30747_alt_30822_size_30854, ___frontier_30747_alt_30822_size_30855, __frontier_30747_to_sparse_30856, __init_arg_30754_local_31353, _unvisited_size_30801, _unvisited_size_30802, _unvisited_stored_30803, _unvisited_stored_30804, _unvisited_est_30805, _unvisited_use_dense_30800, _unvisited_nnz_delta_33114, __unvisited_nnz_delta_33114_local_33184, _unvisited_stored_30806, _unvisited_stored_30807, _unvisited_size_30808, _unvisited_size_30809, _unvisited_to_sparse_30810, _unvisited_size_30811, _unvisited_size_30812, __unvisited_alt_30774_stored_30813, __unvisited_alt_30774_stored_30814, _unvisited_est_30815, __unvisited_nnz_count_30778_local_33528, _unvisited_stored_30816, _unvisited_stored_30817, _unvisited_size_30818, _unvisited_size_30819, _unvisited_to_sparse_30820, ___frontier_30747_alt_30822_size_30858, ___frontier_30747_alt_30822_size_30859, _frontier_stored_30860, _unvisited_stored_30861, _frontier_stored_30862, _G_size_30863, _unvisited_stored_30865, __frontier_30747_est_30866, __frontier_30747_use_dense_30857, ____frontier_30747_alt_30822_nnz_count_30826_local_33885, ___frontier_30747_alt_30822_stored_30867, ___frontier_30747_alt_30822_stored_30868, ___frontier_30747_alt_30822_size_30869, ___frontier_30747_alt_30822_size_30870, __frontier_30747_to_sparse_30871, ___frontier_30747_alt_30822_size_30873, ___frontier_30747_alt_30822_size_30874, _frontier_stored_30875, __unvisited_alt_30774_size_30876, _frontier_stored_30877, _G_size_30878, __unvisited_alt_30774_stored_30880, __frontier_30747_est_30881, __frontier_30747_use_dense_30872, ____frontier_30747_alt_30822_nnz_count_30826_local_34316, ___frontier_30747_alt_30822_stored_30882, ___frontier_30747_alt_30822_stored_30883, ___frontier_30747_alt_30822_size_30884, ___frontier_30747_alt_30822_size_30885, __frontier_30747_to_sparse_30886, __frontier_alt_30758_size_30764, __frontier_alt_30758_size_30765, __frontier_30747_stored_30766, __frontier_30747_stored_30767, _frontier_est_30768, _frontier_use_dense_30763, ___frontier_alt_30758_nnz_count_30762_local_34811, __frontier_alt_30758_stored_30769, __frontier_alt_30758_stored_30770, __frontier_alt_30758_size_30771, __frontier_alt_30758_size_30772, _frontier_to_sparse_30773, ___frontier_alt_30758_nnz_count_30762_local_35175, _nonempty_local_35464, _nonempty_local_35538, _unvisited_in_alt_30821, _condition_30755, _init_arg_30888, _init_arg_30889, _W_alt_30887, __W_alt_30887_nnz_count_30891, _W_in_dense_30890, _init_arg_30904, _init_arg_30905, _upd_alt_30903, __upd_alt_30903_nnz_count_30907, _upd_in_dense_30906, _H_size_30742, _H_size_30743, _H_slice_30741, _init_arg_30756, __init_arg_30756_local_35738, __W_alt_30887_size_30893, __W_alt_30887_size_30894, __H_slice_30741_stored_30895, __H_slice_30741_stored_30896, _W_est_30897, _W_use_dense_30892, ___W_alt_30887_nnz_count_30891_local_35847, __W_alt_30887_stored_30898, __W_alt_30887_stored_30899, __W_alt_30887_size_30900, __W_alt_30887_size_30901, _W_to_sparse_30902, _H_slice_30744, _init_arg_30757, __init_arg_30757_local_36091, __upd_alt_30903_size_30909, __upd_alt_30903_size_30910, __H_slice_30744_stored_30911, __H_slice_30744_stored_30912, _upd_est_30913, _upd_use_dense_30908, ___upd_alt_30903_nnz_count_30907_local_36199, __upd_alt_30903_stored_30914, __upd_alt_30903_stored_30915, __upd_alt_30903_size_30916, __upd_alt_30903_size_30917, _upd_to_sparse_30918, __upd_alt_30903_size_30920, __upd_alt_30903_size_30921, __H_slice_30744_stored_30922, __H_slice_30744_stored_30923, _upd_est_30924, _upd_use_dense_30919, ___upd_alt_30903_nnz_count_30907_local_36492, __upd_alt_30903_stored_30925, __upd_alt_30903_stored_30926, __upd_alt_30903_size_30927, __upd_alt_30903_size_30928, _upd_to_sparse_30929, _d_30752, centrality, _centrality_30750, _nS0_local_36826
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    paths = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    H = Finch.Tensor(Finch.SparseHashLevel{Int64}(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, 0 * Int(nS0[]) + 1)), Finch.PlusOneVector(Int64[])), Int(nS0[])), Int(nG0[]), 1, Finch.SPARSE_HASH_POS_MULTIPLIER, Finch.PlusOneVector(zeros(Int64, 2)), UInt8[], Int64[], Tuple{Int64,Int64,UInt8}[], Int64[], zeros(Int, 1)))
    unvisited = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    _unvisited_nnz_count_30778 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _unvisited_nnz_count_30778 = glam_release!(_unvisited_nnz_count_30778, glam_args)
    bc_update = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    W = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    upd = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(nS0[]) * Int(nG0[]))), Int(nG0[]), Finch.PlusOneVector(zeros(Int64, Int(nS0[]) + 1)), zeros(Bool, Int(nS0[]) * Int(nG0[])), Finch.PlusOneVector(Int64[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    d = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _unvisited_nnz_count_30778 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __unvisited_nnz_count_30778_local_30979 = Finch.Scalar{0, Int64}(0)
    (G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_nnz_count_30778, ) = kernel_7e734a1a3ebf49d9b79e78e8731c9913(S, paths, unvisited, G, H, W, bc_update, nS0, upd, frontier, d, nonempty, _unvisited_nnz_count_30778, __unvisited_nnz_count_30778_local_30979, finch_size(S, 0), finch_size(S, 1), finch_size(unvisited, 0), finch_size(unvisited, 1))
    __unvisited_nnz_count_30778_local_30979 = glam_release!(__unvisited_nnz_count_30778_local_30979, glam_args)
    _init_arg_30748 = glam_size(frontier, 0)
    _init_arg_30749 = glam_size(frontier, 1)
    _frontier_30747 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30748[]) * Int(_init_arg_30749[]))), Int(_init_arg_30749[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30748[]) + 1)), zeros(Bool, Int(_init_arg_30748[]) * Int(_init_arg_30749[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30748[])))
    _init_arg_30748 = glam_release!(_init_arg_30748, glam_args)
    _init_arg_30749 = glam_release!(_init_arg_30749, glam_args)
    _init_arg_30759 = glam_size(frontier, 0)
    _init_arg_30760 = glam_size(frontier, 1)
    _frontier_alt_30758 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30759[]) * Int(_init_arg_30760[]))), Int(_init_arg_30760[])), Int(_init_arg_30759[])))
    _init_arg_30759 = glam_release!(_init_arg_30759, glam_args)
    _init_arg_30760 = glam_release!(_init_arg_30760, glam_args)
    __frontier_alt_30758_nnz_count_30762 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_alt_30758_nnz_count_30762 = glam_release!(__frontier_alt_30758_nnz_count_30762, glam_args)
    _frontier_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_dcb7d64f25d14d67b0563628c638e811(_frontier_30747, _frontier_alt_30758, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _frontier_in_dense_30761)
    _init_arg_30775 = glam_size(unvisited, 0)
    _init_arg_30776 = glam_size(unvisited, 1)
    _unvisited_alt_30774 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_30775[]) * Int(_init_arg_30776[]))), Int(_init_arg_30776[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_30775[]) + 1)), zeros(Bool, Int(_init_arg_30775[]) * Int(_init_arg_30776[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_30775[])))
    _init_arg_30775 = glam_release!(_init_arg_30775, glam_args)
    _init_arg_30776 = glam_release!(_init_arg_30776, glam_args)
    _unvisited_in_dense_30777 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_e95c8b8ae06d4676bf1d80b88f44aa04(_frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, _unvisited_in_dense_30777)
    _init_arg_30823 = glam_size(_frontier_30747, 0)
    _init_arg_30824 = glam_size(_frontier_30747, 1)
    __frontier_30747_alt_30822 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30823[]) * Int(_init_arg_30824[]))), Int(_init_arg_30824[])), Int(_init_arg_30823[])))
    _init_arg_30823 = glam_release!(_init_arg_30823, glam_args)
    _init_arg_30824 = glam_release!(_init_arg_30824, glam_args)
    ___frontier_30747_alt_30822_nnz_count_30826 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __frontier_30747_in_dense_30825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_213bddf73aa3498e9d3920195855ac84(__frontier_30747_alt_30822, _frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, __frontier_30747_in_dense_30825)
    _G_stored_30834 = glam_dimension_size(G, 1)
    _G_stored_30849 = glam_dimension_size(G, 1)
    _G_stored_30864 = glam_dimension_size(G, 1)
    _G_stored_30879 = glam_dimension_size(G, 1)
    while nonempty[]
        nonempty = glam_release!(nonempty, glam_args)
        (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_442181ea1afc47abab6f36d763217a8a(d, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, frontier, nS0, paths, unvisited, upd)
        __frontier_30747_in_dense_30825 = glam_release!(__frontier_30747_in_dense_30825, glam_args)
        if _frontier_in_dense_30761[]
            _frontier_in_dense_30761 = glam_release!(_frontier_in_dense_30761, glam_args)
            _init_arg_30754 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_30754_local_31281 = Finch.Scalar{0, Int64}(0)
            (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ce284186ebdb4d83b61a30327e51a6ec(paths, _frontier_alt_30758, d, H, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _unvisited_alt_30774, _unvisited_in_dense_30777, G, W, bc_update, frontier, nS0, unvisited, upd, _init_arg_30754, __init_arg_30754_local_31281, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_30754_local_31281 = glam_release!(__init_arg_30754_local_31281, glam_args)
            _init_arg_30754 = glam_release!(_init_arg_30754, glam_args)
            if _unvisited_in_dense_30777[]
                _unvisited_in_dense_30777 = glam_release!(_unvisited_in_dense_30777, glam_args)
                _unvisited_size_30780 = glam_size(unvisited, 0)
                _unvisited_size_30781 = glam_size(unvisited, 1)
                _unvisited_stored_30782 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 0)
                _unvisited_stored_30783 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 1)
                _unvisited_est_30784 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1f877b075be43709b313df47228e8e7(_unvisited_stored_30782, _unvisited_stored_30783, _unvisited_size_30780, _unvisited_size_30781, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30784, _unvisited_use_dense_30779)
                _unvisited_est_30784 = glam_release!(_unvisited_est_30784, glam_args)
                _unvisited_size_30780 = glam_release!(_unvisited_size_30780, glam_args)
                _unvisited_size_30781 = glam_release!(_unvisited_size_30781, glam_args)
                _unvisited_stored_30782 = glam_release!(_unvisited_stored_30782, glam_args)
                _unvisited_stored_30783 = glam_release!(_unvisited_stored_30783, glam_args)
                if _unvisited_use_dense_30779[]
                    _unvisited_nnz_delta_31494 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_31494_local_31564 = Finch.Scalar{0, Int64}(0)
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30778, ) = kernel_9b679269af344d0ca5cb0316408f4e66(unvisited, _frontier_alt_30758, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_nnz_count_30778, _unvisited_nnz_delta_31494, __unvisited_nnz_delta_31494_local_31564, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_31494_local_31564 = glam_release!(__unvisited_nnz_delta_31494_local_31564, glam_args)
                    _unvisited_nnz_delta_31494 = glam_release!(_unvisited_nnz_delta_31494, glam_args)
                    _unvisited_use_dense_30779 = glam_release!(_unvisited_use_dense_30779, glam_args)
                    _unvisited_stored_30785 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 0)
                    _unvisited_stored_30786 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 1)
                    _unvisited_size_30787 = glam_size(unvisited, 0)
                    _unvisited_size_30788 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_to_sparse_30789, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf8dc3f8ee4b4d98b40a239f787582f8(_unvisited_stored_30785, _unvisited_stored_30786, _unvisited_size_30787, _unvisited_size_30788, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30779, _unvisited_to_sparse_30789)
                    _unvisited_size_30787 = glam_release!(_unvisited_size_30787, glam_args)
                    _unvisited_size_30788 = glam_release!(_unvisited_size_30788, glam_args)
                    _unvisited_stored_30785 = glam_release!(_unvisited_stored_30785, glam_args)
                    _unvisited_stored_30786 = glam_release!(_unvisited_stored_30786, glam_args)
                    if _unvisited_to_sparse_30789[]
                        _unvisited_to_sparse_30789 = glam_release!(_unvisited_to_sparse_30789, glam_args)
                        _unvisited_alt_30774 = glam_release!(_unvisited_alt_30774, glam_args)
                        _unvisited_alt_30774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2e4fe80bd4da46b08ce29803dbeea512(unvisited, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30774, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30789 = glam_release!(_unvisited_to_sparse_30789, glam_args)
                    end
                else
                    _unvisited_alt_30774 = glam_release!(_unvisited_alt_30774, glam_args)
                    _unvisited_alt_30774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_60ce2aef25b7429d858bb8fdca5fa365(unvisited, _frontier_alt_30758, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30774, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_30777 = glam_release!(_unvisited_in_dense_30777, glam_args)
                _unvisited_size_30790 = glam_size(unvisited, 0)
                _unvisited_size_30791 = glam_size(unvisited, 1)
                __unvisited_alt_30774_stored_30792 = glam_dimension_size(_unvisited_alt_30774, 0)
                __unvisited_alt_30774_stored_30793 = glam_dimension_size(_unvisited_alt_30774, 1)
                _unvisited_est_30794 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1f877b075be43709b313df47228e8e7(__unvisited_alt_30774_stored_30792, __unvisited_alt_30774_stored_30793, _unvisited_size_30790, _unvisited_size_30791, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30794, _unvisited_use_dense_30779)
                __unvisited_alt_30774_stored_30792 = glam_release!(__unvisited_alt_30774_stored_30792, glam_args)
                __unvisited_alt_30774_stored_30793 = glam_release!(__unvisited_alt_30774_stored_30793, glam_args)
                _unvisited_est_30794 = glam_release!(_unvisited_est_30794, glam_args)
                _unvisited_size_30790 = glam_release!(_unvisited_size_30790, glam_args)
                _unvisited_size_30791 = glam_release!(_unvisited_size_30791, glam_args)
                if _unvisited_use_dense_30779[]
                    _unvisited_nnz_count_30778 = glam_release!(_unvisited_nnz_count_30778, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_30774, 0), finch_size(_unvisited_alt_30774, 1), ))
                    _unvisited_nnz_count_30778 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_30778_local_31908 = Finch.Scalar{0, Int64}(0)
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30778, ) = kernel_14bb8e214cfa4f568fa3dfb043d045a0(_unvisited_alt_30774, _frontier_alt_30758, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, G, H, W, bc_update, d, frontier, nS0, paths, upd, unvisited, _unvisited_nnz_count_30778, __unvisited_nnz_count_30778_local_31908, finch_size(_unvisited_alt_30774, 0), finch_size(_unvisited_alt_30774, 1))
                    __unvisited_nnz_count_30778_local_31908 = glam_release!(__unvisited_nnz_count_30778_local_31908, glam_args)
                    _unvisited_use_dense_30779 = glam_release!(_unvisited_use_dense_30779, glam_args)
                    _unvisited_stored_30795 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 0)
                    _unvisited_stored_30796 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 1)
                    _unvisited_size_30797 = glam_size(unvisited, 0)
                    _unvisited_size_30798 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30779 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30799 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_to_sparse_30799, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf8dc3f8ee4b4d98b40a239f787582f8(_unvisited_stored_30795, _unvisited_stored_30796, _unvisited_size_30797, _unvisited_size_30798, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30779, _unvisited_to_sparse_30799)
                    _unvisited_size_30797 = glam_release!(_unvisited_size_30797, glam_args)
                    _unvisited_size_30798 = glam_release!(_unvisited_size_30798, glam_args)
                    _unvisited_stored_30795 = glam_release!(_unvisited_stored_30795, glam_args)
                    _unvisited_stored_30796 = glam_release!(_unvisited_stored_30796, glam_args)
                    if _unvisited_to_sparse_30799[]
                        _unvisited_to_sparse_30799 = glam_release!(_unvisited_to_sparse_30799, glam_args)
                        _unvisited_alt_30774 = glam_release!(_unvisited_alt_30774, glam_args)
                        _unvisited_alt_30774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2e4fe80bd4da46b08ce29803dbeea512(unvisited, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30774, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30799 = glam_release!(_unvisited_to_sparse_30799, glam_args)
                    end
                else
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b214473695b147bea2e43a48392de2c2(_unvisited_alt_30774, _frontier_alt_30758, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_30774, 0), finch_size(_unvisited_alt_30774, 1))
                end
            end
            _unvisited_in_dense_30777 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, _unvisited_use_dense_30779, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f5ab3ad1de864b59a60bdaba0c7ff7d9(_unvisited_use_dense_30779, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_30777)
            if _unvisited_use_dense_30779[]
                _unvisited_use_dense_30779 = glam_release!(_unvisited_use_dense_30779, glam_args)
                ___frontier_30747_alt_30822_size_30828 = glam_size(__frontier_30747_alt_30822, 0)
                ___frontier_30747_alt_30822_size_30829 = glam_size(__frontier_30747_alt_30822, 1)
                __frontier_alt_30758_size_30830 = glam_size(_frontier_alt_30758, 0)
                _unvisited_stored_30831 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 0)
                __frontier_alt_30758_size_30832 = glam_size(_frontier_alt_30758, 1)
                _G_size_30833 = glam_size(G, 0)
                _unvisited_stored_30835 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 1)
                __frontier_30747_est_30836 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_30747_use_dense_30827 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_use_dense_30827, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b71d371790d940aa9fc826e056ff813e(__frontier_alt_30758_size_30830, _unvisited_stored_30831, __frontier_alt_30758_size_30832, _G_size_30833, _G_stored_30834, _unvisited_stored_30835, ___frontier_30747_alt_30822_size_30828, ___frontier_30747_alt_30822_size_30829, __frontier_30747_alt_30822, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_est_30836, __frontier_30747_use_dense_30827)
                ___frontier_30747_alt_30822_size_30828 = glam_release!(___frontier_30747_alt_30822_size_30828, glam_args)
                ___frontier_30747_alt_30822_size_30829 = glam_release!(___frontier_30747_alt_30822_size_30829, glam_args)
                __frontier_30747_est_30836 = glam_release!(__frontier_30747_est_30836, glam_args)
                __frontier_alt_30758_size_30830 = glam_release!(__frontier_alt_30758_size_30830, glam_args)
                __frontier_alt_30758_size_30832 = glam_release!(__frontier_alt_30758_size_30832, glam_args)
                _G_size_30833 = glam_release!(_G_size_30833, glam_args)
                _unvisited_stored_30831 = glam_release!(_unvisited_stored_30831, glam_args)
                _unvisited_stored_30835 = glam_release!(_unvisited_stored_30835, glam_args)
                if __frontier_30747_use_dense_30827[]
                    ___frontier_30747_alt_30822_nnz_count_30826 = glam_release!(___frontier_30747_alt_30822_nnz_count_30826, glam_args)
                    __frontier_30747_alt_30822 = glam_release!(__frontier_30747_alt_30822, glam_args)
                    __frontier_30747_alt_30822 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30758, 0), finch_size(G, 1), ))
                    ___frontier_30747_alt_30822_nnz_count_30826 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_30747_alt_30822_nnz_count_30826_local_32265 = Finch.Scalar{0, Int64}(0)
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30747_alt_30822_nnz_count_30826, ) = kernel_d30be24381724db4917b5d6ac4291816(_frontier_alt_30758, G, unvisited, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _unvisited_alt_30774, _unvisited_in_dense_30777, H, W, bc_update, d, frontier, nS0, paths, upd, __frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, ____frontier_30747_alt_30822_nnz_count_30826_local_32265, finch_size(_frontier_alt_30758, 0), finch_size(_frontier_alt_30758, 1), finch_size(G, 1))
                    ____frontier_30747_alt_30822_nnz_count_30826_local_32265 = glam_release!(____frontier_30747_alt_30822_nnz_count_30826_local_32265, glam_args)
                    __frontier_30747_use_dense_30827 = glam_release!(__frontier_30747_use_dense_30827, glam_args)
                    ___frontier_30747_alt_30822_stored_30837 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 0)
                    ___frontier_30747_alt_30822_stored_30838 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 1)
                    ___frontier_30747_alt_30822_size_30839 = glam_size(__frontier_30747_alt_30822, 0)
                    ___frontier_30747_alt_30822_size_30840 = glam_size(__frontier_30747_alt_30822, 1)
                    __frontier_30747_use_dense_30827 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_30747_to_sparse_30841 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_30747_alt_30822, __frontier_30747_to_sparse_30841, __frontier_30747_use_dense_30827, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d54ed70d76ab4b8d990aef719f345b10(___frontier_30747_alt_30822_stored_30837, ___frontier_30747_alt_30822_stored_30838, ___frontier_30747_alt_30822_size_30839, ___frontier_30747_alt_30822_size_30840, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_use_dense_30827, __frontier_30747_to_sparse_30841)
                    ___frontier_30747_alt_30822_size_30839 = glam_release!(___frontier_30747_alt_30822_size_30839, glam_args)
                    ___frontier_30747_alt_30822_size_30840 = glam_release!(___frontier_30747_alt_30822_size_30840, glam_args)
                    ___frontier_30747_alt_30822_stored_30837 = glam_release!(___frontier_30747_alt_30822_stored_30837, glam_args)
                    ___frontier_30747_alt_30822_stored_30838 = glam_release!(___frontier_30747_alt_30822_stored_30838, glam_args)
                    if __frontier_30747_to_sparse_30841[]
                        __frontier_30747_to_sparse_30841 = glam_release!(__frontier_30747_to_sparse_30841, glam_args)
                        _frontier_30747 = glam_release!(_frontier_30747, glam_args)
                        _frontier_30747 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1), ))
                        (__frontier_30747_alt_30822, __frontier_30747_use_dense_30827, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a05273090ba04c63bb5d2c8d9021a01d(__frontier_30747_alt_30822, __frontier_30747_use_dense_30827, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30747, finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1))
                    else
                        __frontier_30747_to_sparse_30841 = glam_release!(__frontier_30747_to_sparse_30841, glam_args)
                    end
                else
                    _frontier_30747 = glam_release!(_frontier_30747, glam_args)
                    _frontier_30747 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30758, 0), finch_size(G, 1), ))
                    (__frontier_30747_alt_30822, __frontier_30747_use_dense_30827, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9467438e71094e6cac156239f004040b(_frontier_alt_30758, G, unvisited, __frontier_30747_alt_30822, __frontier_30747_use_dense_30827, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _unvisited_alt_30774, _unvisited_in_dense_30777, H, W, bc_update, d, frontier, nS0, paths, upd, _frontier_30747, finch_size(_frontier_alt_30758, 0), finch_size(_frontier_alt_30758, 1), finch_size(G, 1))
                end
                __frontier_30747_in_dense_30825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_98a8c97f3dfc498188b2ba39cd371907(__frontier_30747_use_dense_30827, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_in_dense_30825)
                __frontier_30747_use_dense_30827 = glam_release!(__frontier_30747_use_dense_30827, glam_args)
            else
                _unvisited_use_dense_30779 = glam_release!(_unvisited_use_dense_30779, glam_args)
                ___frontier_30747_alt_30822_size_30843 = glam_size(__frontier_30747_alt_30822, 0)
                ___frontier_30747_alt_30822_size_30844 = glam_size(__frontier_30747_alt_30822, 1)
                __frontier_alt_30758_size_30845 = glam_size(_frontier_alt_30758, 0)
                __unvisited_alt_30774_size_30846 = glam_size(_unvisited_alt_30774, 0)
                __frontier_alt_30758_size_30847 = glam_size(_frontier_alt_30758, 1)
                _G_size_30848 = glam_size(G, 0)
                __unvisited_alt_30774_stored_30850 = glam_dimension_size(_unvisited_alt_30774, 1)
                __frontier_30747_est_30851 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_30747_use_dense_30842 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_use_dense_30842, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_ef65f3dce29a4de1b9a3fc0fe63a501a(__frontier_alt_30758_size_30845, __unvisited_alt_30774_size_30846, __frontier_alt_30758_size_30847, _G_size_30848, _G_stored_30849, __unvisited_alt_30774_stored_30850, ___frontier_30747_alt_30822_size_30843, ___frontier_30747_alt_30822_size_30844, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_est_30851, __frontier_30747_use_dense_30842)
                ___frontier_30747_alt_30822_size_30843 = glam_release!(___frontier_30747_alt_30822_size_30843, glam_args)
                ___frontier_30747_alt_30822_size_30844 = glam_release!(___frontier_30747_alt_30822_size_30844, glam_args)
                __frontier_30747_est_30851 = glam_release!(__frontier_30747_est_30851, glam_args)
                __frontier_alt_30758_size_30845 = glam_release!(__frontier_alt_30758_size_30845, glam_args)
                __frontier_alt_30758_size_30847 = glam_release!(__frontier_alt_30758_size_30847, glam_args)
                __unvisited_alt_30774_size_30846 = glam_release!(__unvisited_alt_30774_size_30846, glam_args)
                __unvisited_alt_30774_stored_30850 = glam_release!(__unvisited_alt_30774_stored_30850, glam_args)
                _G_size_30848 = glam_release!(_G_size_30848, glam_args)
                if __frontier_30747_use_dense_30842[]
                    ___frontier_30747_alt_30822_nnz_count_30826 = glam_release!(___frontier_30747_alt_30822_nnz_count_30826, glam_args)
                    __frontier_30747_alt_30822 = glam_release!(__frontier_30747_alt_30822, glam_args)
                    __frontier_30747_alt_30822 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_alt_30758, 0), finch_size(G, 1), ))
                    ___frontier_30747_alt_30822_nnz_count_30826 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_30747_alt_30822_nnz_count_30826_local_32696 = Finch.Scalar{0, Int64}(0)
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30747_alt_30822_nnz_count_30826, ) = kernel_a2d11e131604451bb007cd4618cf8253(_frontier_alt_30758, G, _unvisited_alt_30774, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _unvisited_in_dense_30777, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, ____frontier_30747_alt_30822_nnz_count_30826_local_32696, finch_size(_frontier_alt_30758, 0), finch_size(_frontier_alt_30758, 1), finch_size(G, 1))
                    ____frontier_30747_alt_30822_nnz_count_30826_local_32696 = glam_release!(____frontier_30747_alt_30822_nnz_count_30826_local_32696, glam_args)
                    __frontier_30747_use_dense_30842 = glam_release!(__frontier_30747_use_dense_30842, glam_args)
                    ___frontier_30747_alt_30822_stored_30852 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 0)
                    ___frontier_30747_alt_30822_stored_30853 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 1)
                    ___frontier_30747_alt_30822_size_30854 = glam_size(__frontier_30747_alt_30822, 0)
                    ___frontier_30747_alt_30822_size_30855 = glam_size(__frontier_30747_alt_30822, 1)
                    __frontier_30747_use_dense_30842 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_30747_to_sparse_30856 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_30747_alt_30822, __frontier_30747_to_sparse_30856, __frontier_30747_use_dense_30842, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d54ed70d76ab4b8d990aef719f345b10(___frontier_30747_alt_30822_stored_30852, ___frontier_30747_alt_30822_stored_30853, ___frontier_30747_alt_30822_size_30854, ___frontier_30747_alt_30822_size_30855, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_use_dense_30842, __frontier_30747_to_sparse_30856)
                    ___frontier_30747_alt_30822_size_30854 = glam_release!(___frontier_30747_alt_30822_size_30854, glam_args)
                    ___frontier_30747_alt_30822_size_30855 = glam_release!(___frontier_30747_alt_30822_size_30855, glam_args)
                    ___frontier_30747_alt_30822_stored_30852 = glam_release!(___frontier_30747_alt_30822_stored_30852, glam_args)
                    ___frontier_30747_alt_30822_stored_30853 = glam_release!(___frontier_30747_alt_30822_stored_30853, glam_args)
                    if __frontier_30747_to_sparse_30856[]
                        __frontier_30747_to_sparse_30856 = glam_release!(__frontier_30747_to_sparse_30856, glam_args)
                        _frontier_30747 = glam_release!(_frontier_30747, glam_args)
                        _frontier_30747 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1), ))
                        (__frontier_30747_alt_30822, __frontier_30747_use_dense_30842, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a05273090ba04c63bb5d2c8d9021a01d(__frontier_30747_alt_30822, __frontier_30747_use_dense_30842, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30747, finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1))
                    else
                        __frontier_30747_to_sparse_30856 = glam_release!(__frontier_30747_to_sparse_30856, glam_args)
                    end
                else
                    _frontier_30747 = glam_release!(_frontier_30747, glam_args)
                    _frontier_30747 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30758, 0), finch_size(G, 1), ))
                    (__frontier_30747_alt_30822, __frontier_30747_use_dense_30842, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f2e4ed27869f497a9d3f3670472270d9(_frontier_alt_30758, G, _unvisited_alt_30774, __frontier_30747_alt_30822, __frontier_30747_use_dense_30842, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _unvisited_in_dense_30777, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30747, finch_size(_frontier_alt_30758, 0), finch_size(_frontier_alt_30758, 1), finch_size(G, 1))
                end
                __frontier_30747_in_dense_30825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_98a8c97f3dfc498188b2ba39cd371907(__frontier_30747_use_dense_30842, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_in_dense_30825)
                __frontier_30747_use_dense_30842 = glam_release!(__frontier_30747_use_dense_30842, glam_args)
            end
        else
            _frontier_in_dense_30761 = glam_release!(_frontier_in_dense_30761, glam_args)
            _init_arg_30754 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __init_arg_30754_local_31353 = Finch.Scalar{0, Int64}(0)
            (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_48d3fc1bd8d24b3f97a8be68f841d056(paths, frontier, d, H, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, W, bc_update, nS0, unvisited, upd, _init_arg_30754, __init_arg_30754_local_31353, finch_size(paths, 0), finch_size(paths, 1))
            __init_arg_30754_local_31353 = glam_release!(__init_arg_30754_local_31353, glam_args)
            _init_arg_30754 = glam_release!(_init_arg_30754, glam_args)
            if _unvisited_in_dense_30777[]
                _unvisited_in_dense_30777 = glam_release!(_unvisited_in_dense_30777, glam_args)
                _unvisited_size_30801 = glam_size(unvisited, 0)
                _unvisited_size_30802 = glam_size(unvisited, 1)
                _unvisited_stored_30803 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 0)
                _unvisited_stored_30804 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 1)
                _unvisited_est_30805 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30800 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1f877b075be43709b313df47228e8e7(_unvisited_stored_30803, _unvisited_stored_30804, _unvisited_size_30801, _unvisited_size_30802, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30805, _unvisited_use_dense_30800)
                _unvisited_est_30805 = glam_release!(_unvisited_est_30805, glam_args)
                _unvisited_size_30801 = glam_release!(_unvisited_size_30801, glam_args)
                _unvisited_size_30802 = glam_release!(_unvisited_size_30802, glam_args)
                _unvisited_stored_30803 = glam_release!(_unvisited_stored_30803, glam_args)
                _unvisited_stored_30804 = glam_release!(_unvisited_stored_30804, glam_args)
                if _unvisited_use_dense_30800[]
                    _unvisited_nnz_delta_33114 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_delta_33114_local_33184 = Finch.Scalar{0, Int64}(0)
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30778, ) = kernel_b348d5561d1a4307b97c818d4b45fcd7(unvisited, frontier, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_nnz_count_30778, _unvisited_nnz_delta_33114, __unvisited_nnz_delta_33114_local_33184, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    __unvisited_nnz_delta_33114_local_33184 = glam_release!(__unvisited_nnz_delta_33114_local_33184, glam_args)
                    _unvisited_nnz_delta_33114 = glam_release!(_unvisited_nnz_delta_33114, glam_args)
                    _unvisited_use_dense_30800 = glam_release!(_unvisited_use_dense_30800, glam_args)
                    _unvisited_stored_30806 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 0)
                    _unvisited_stored_30807 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 1)
                    _unvisited_size_30808 = glam_size(unvisited, 0)
                    _unvisited_size_30809 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30800 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30810 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_to_sparse_30810, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf8dc3f8ee4b4d98b40a239f787582f8(_unvisited_stored_30806, _unvisited_stored_30807, _unvisited_size_30808, _unvisited_size_30809, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30800, _unvisited_to_sparse_30810)
                    _unvisited_size_30808 = glam_release!(_unvisited_size_30808, glam_args)
                    _unvisited_size_30809 = glam_release!(_unvisited_size_30809, glam_args)
                    _unvisited_stored_30806 = glam_release!(_unvisited_stored_30806, glam_args)
                    _unvisited_stored_30807 = glam_release!(_unvisited_stored_30807, glam_args)
                    if _unvisited_to_sparse_30810[]
                        _unvisited_to_sparse_30810 = glam_release!(_unvisited_to_sparse_30810, glam_args)
                        _unvisited_alt_30774 = glam_release!(_unvisited_alt_30774, glam_args)
                        _unvisited_alt_30774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2e4fe80bd4da46b08ce29803dbeea512(unvisited, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30774, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30810 = glam_release!(_unvisited_to_sparse_30810, glam_args)
                    end
                else
                    _unvisited_alt_30774 = glam_release!(_unvisited_alt_30774, glam_args)
                    _unvisited_alt_30774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9d95ffd0a13142878ef46749acde8bdd(unvisited, frontier, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_use_dense_30800, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_alt_30774, finch_size(unvisited, 0), finch_size(unvisited, 1))
                end
            else
                _unvisited_in_dense_30777 = glam_release!(_unvisited_in_dense_30777, glam_args)
                _unvisited_size_30811 = glam_size(unvisited, 0)
                _unvisited_size_30812 = glam_size(unvisited, 1)
                __unvisited_alt_30774_stored_30813 = glam_dimension_size(_unvisited_alt_30774, 0)
                __unvisited_alt_30774_stored_30814 = glam_dimension_size(_unvisited_alt_30774, 1)
                _unvisited_est_30815 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _unvisited_use_dense_30800 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_e1f877b075be43709b313df47228e8e7(__unvisited_alt_30774_stored_30813, __unvisited_alt_30774_stored_30814, _unvisited_size_30811, _unvisited_size_30812, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_est_30815, _unvisited_use_dense_30800)
                __unvisited_alt_30774_stored_30813 = glam_release!(__unvisited_alt_30774_stored_30813, glam_args)
                __unvisited_alt_30774_stored_30814 = glam_release!(__unvisited_alt_30774_stored_30814, glam_args)
                _unvisited_est_30815 = glam_release!(_unvisited_est_30815, glam_args)
                _unvisited_size_30811 = glam_release!(_unvisited_size_30811, glam_args)
                _unvisited_size_30812 = glam_release!(_unvisited_size_30812, glam_args)
                if _unvisited_use_dense_30800[]
                    _unvisited_nnz_count_30778 = glam_release!(_unvisited_nnz_count_30778, glam_args)
                    unvisited = glam_release!(unvisited, glam_args)
                    unvisited = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_unvisited_alt_30774, 0), finch_size(_unvisited_alt_30774, 1), ))
                    _unvisited_nnz_count_30778 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __unvisited_nnz_count_30778_local_33528 = Finch.Scalar{0, Int64}(0)
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_nnz_count_30778, ) = kernel_d177f44191534e60af2053f30e029428(_unvisited_alt_30774, frontier, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, G, H, W, bc_update, d, nS0, paths, upd, unvisited, _unvisited_nnz_count_30778, __unvisited_nnz_count_30778_local_33528, finch_size(_unvisited_alt_30774, 0), finch_size(_unvisited_alt_30774, 1))
                    __unvisited_nnz_count_30778_local_33528 = glam_release!(__unvisited_nnz_count_30778_local_33528, glam_args)
                    _unvisited_use_dense_30800 = glam_release!(_unvisited_use_dense_30800, glam_args)
                    _unvisited_stored_30816 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 0)
                    _unvisited_stored_30817 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 1)
                    _unvisited_size_30818 = glam_size(unvisited, 0)
                    _unvisited_size_30819 = glam_size(unvisited, 1)
                    _unvisited_use_dense_30800 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _unvisited_to_sparse_30820 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_to_sparse_30820, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cf8dc3f8ee4b4d98b40a239f787582f8(_unvisited_stored_30816, _unvisited_stored_30817, _unvisited_size_30818, _unvisited_size_30819, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_use_dense_30800, _unvisited_to_sparse_30820)
                    _unvisited_size_30818 = glam_release!(_unvisited_size_30818, glam_args)
                    _unvisited_size_30819 = glam_release!(_unvisited_size_30819, glam_args)
                    _unvisited_stored_30816 = glam_release!(_unvisited_stored_30816, glam_args)
                    _unvisited_stored_30817 = glam_release!(_unvisited_stored_30817, glam_args)
                    if _unvisited_to_sparse_30820[]
                        _unvisited_to_sparse_30820 = glam_release!(_unvisited_to_sparse_30820, glam_args)
                        _unvisited_alt_30774 = glam_release!(_unvisited_alt_30774, glam_args)
                        _unvisited_alt_30774 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(unvisited, 0), finch_size(unvisited, 1), ))
                        (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_2e4fe80bd4da46b08ce29803dbeea512(unvisited, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, upd, _unvisited_alt_30774, finch_size(unvisited, 0), finch_size(unvisited, 1))
                    else
                        _unvisited_to_sparse_30820 = glam_release!(_unvisited_to_sparse_30820, glam_args)
                    end
                else
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_cb173bae094247f192580335ffcaf2b0(_unvisited_alt_30774, frontier, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_use_dense_30800, G, H, W, bc_update, d, nS0, paths, unvisited, upd, finch_size(_unvisited_alt_30774, 0), finch_size(_unvisited_alt_30774, 1))
                end
            end
            _unvisited_in_dense_30777 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, _unvisited_use_dense_30800, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_f5ab3ad1de864b59a60bdaba0c7ff7d9(_unvisited_use_dense_30800, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _unvisited_in_dense_30777)
            if _unvisited_use_dense_30800[]
                _unvisited_use_dense_30800 = glam_release!(_unvisited_use_dense_30800, glam_args)
                ___frontier_30747_alt_30822_size_30858 = glam_size(__frontier_30747_alt_30822, 0)
                ___frontier_30747_alt_30822_size_30859 = glam_size(__frontier_30747_alt_30822, 1)
                _frontier_stored_30860 = glam_dimension_size(frontier, 0)
                _unvisited_stored_30861 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 0)
                _frontier_stored_30862 = glam_dimension_size(frontier, 1)
                _G_size_30863 = glam_size(G, 0)
                _unvisited_stored_30865 = glam_nnz(unvisited, _unvisited_nnz_count_30778, 1)
                __frontier_30747_est_30866 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_30747_use_dense_30857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_use_dense_30857, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_9fd735789add47f18329db38dfed1793(_frontier_stored_30860, _unvisited_stored_30861, _frontier_stored_30862, _G_size_30863, _G_stored_30864, _unvisited_stored_30865, ___frontier_30747_alt_30822_size_30858, ___frontier_30747_alt_30822_size_30859, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_est_30866, __frontier_30747_use_dense_30857)
                ___frontier_30747_alt_30822_size_30858 = glam_release!(___frontier_30747_alt_30822_size_30858, glam_args)
                ___frontier_30747_alt_30822_size_30859 = glam_release!(___frontier_30747_alt_30822_size_30859, glam_args)
                __frontier_30747_est_30866 = glam_release!(__frontier_30747_est_30866, glam_args)
                _G_size_30863 = glam_release!(_G_size_30863, glam_args)
                _frontier_stored_30860 = glam_release!(_frontier_stored_30860, glam_args)
                _frontier_stored_30862 = glam_release!(_frontier_stored_30862, glam_args)
                _unvisited_stored_30861 = glam_release!(_unvisited_stored_30861, glam_args)
                _unvisited_stored_30865 = glam_release!(_unvisited_stored_30865, glam_args)
                if __frontier_30747_use_dense_30857[]
                    ___frontier_30747_alt_30822_nnz_count_30826 = glam_release!(___frontier_30747_alt_30822_nnz_count_30826, glam_args)
                    __frontier_30747_alt_30822 = glam_release!(__frontier_30747_alt_30822, glam_args)
                    __frontier_30747_alt_30822 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_30747_alt_30822_nnz_count_30826 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_30747_alt_30822_nnz_count_30826_local_33885 = Finch.Scalar{0, Int64}(0)
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30747_alt_30822_nnz_count_30826, ) = kernel_900033bca262483aa0b40f886e59dafd(frontier, G, unvisited, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, H, W, bc_update, d, nS0, paths, upd, __frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, ____frontier_30747_alt_30822_nnz_count_30826_local_33885, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_30747_alt_30822_nnz_count_30826_local_33885 = glam_release!(____frontier_30747_alt_30822_nnz_count_30826_local_33885, glam_args)
                    __frontier_30747_use_dense_30857 = glam_release!(__frontier_30747_use_dense_30857, glam_args)
                    ___frontier_30747_alt_30822_stored_30867 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 0)
                    ___frontier_30747_alt_30822_stored_30868 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 1)
                    ___frontier_30747_alt_30822_size_30869 = glam_size(__frontier_30747_alt_30822, 0)
                    ___frontier_30747_alt_30822_size_30870 = glam_size(__frontier_30747_alt_30822, 1)
                    __frontier_30747_use_dense_30857 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_30747_to_sparse_30871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_30747_alt_30822, __frontier_30747_to_sparse_30871, __frontier_30747_use_dense_30857, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d54ed70d76ab4b8d990aef719f345b10(___frontier_30747_alt_30822_stored_30867, ___frontier_30747_alt_30822_stored_30868, ___frontier_30747_alt_30822_size_30869, ___frontier_30747_alt_30822_size_30870, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_use_dense_30857, __frontier_30747_to_sparse_30871)
                    ___frontier_30747_alt_30822_size_30869 = glam_release!(___frontier_30747_alt_30822_size_30869, glam_args)
                    ___frontier_30747_alt_30822_size_30870 = glam_release!(___frontier_30747_alt_30822_size_30870, glam_args)
                    ___frontier_30747_alt_30822_stored_30867 = glam_release!(___frontier_30747_alt_30822_stored_30867, glam_args)
                    ___frontier_30747_alt_30822_stored_30868 = glam_release!(___frontier_30747_alt_30822_stored_30868, glam_args)
                    if __frontier_30747_to_sparse_30871[]
                        __frontier_30747_to_sparse_30871 = glam_release!(__frontier_30747_to_sparse_30871, glam_args)
                        _frontier_30747 = glam_release!(_frontier_30747, glam_args)
                        _frontier_30747 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1), ))
                        (__frontier_30747_alt_30822, __frontier_30747_use_dense_30857, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a05273090ba04c63bb5d2c8d9021a01d(__frontier_30747_alt_30822, __frontier_30747_use_dense_30857, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30747, finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1))
                    else
                        __frontier_30747_to_sparse_30871 = glam_release!(__frontier_30747_to_sparse_30871, glam_args)
                    end
                else
                    _frontier_30747 = glam_release!(_frontier_30747, glam_args)
                    _frontier_30747 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_30747_alt_30822, __frontier_30747_use_dense_30857, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_069003e8ad96463a9446397d1454f121(frontier, G, unvisited, __frontier_30747_alt_30822, __frontier_30747_use_dense_30857, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, H, W, bc_update, d, nS0, paths, upd, _frontier_30747, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_30747_in_dense_30825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_98a8c97f3dfc498188b2ba39cd371907(__frontier_30747_use_dense_30857, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_in_dense_30825)
                __frontier_30747_use_dense_30857 = glam_release!(__frontier_30747_use_dense_30857, glam_args)
            else
                _unvisited_use_dense_30800 = glam_release!(_unvisited_use_dense_30800, glam_args)
                ___frontier_30747_alt_30822_size_30873 = glam_size(__frontier_30747_alt_30822, 0)
                ___frontier_30747_alt_30822_size_30874 = glam_size(__frontier_30747_alt_30822, 1)
                _frontier_stored_30875 = glam_dimension_size(frontier, 0)
                __unvisited_alt_30774_size_30876 = glam_size(_unvisited_alt_30774, 0)
                _frontier_stored_30877 = glam_dimension_size(frontier, 1)
                _G_size_30878 = glam_size(G, 0)
                __unvisited_alt_30774_stored_30880 = glam_dimension_size(_unvisited_alt_30774, 1)
                __frontier_30747_est_30881 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __frontier_30747_use_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_use_dense_30872, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_b702c2d4dccc497cb720258c12d172cb(_frontier_stored_30875, __unvisited_alt_30774_size_30876, _frontier_stored_30877, _G_size_30878, _G_stored_30879, __unvisited_alt_30774_stored_30880, ___frontier_30747_alt_30822_size_30873, ___frontier_30747_alt_30822_size_30874, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_est_30881, __frontier_30747_use_dense_30872)
                ___frontier_30747_alt_30822_size_30873 = glam_release!(___frontier_30747_alt_30822_size_30873, glam_args)
                ___frontier_30747_alt_30822_size_30874 = glam_release!(___frontier_30747_alt_30822_size_30874, glam_args)
                __frontier_30747_est_30881 = glam_release!(__frontier_30747_est_30881, glam_args)
                __unvisited_alt_30774_size_30876 = glam_release!(__unvisited_alt_30774_size_30876, glam_args)
                __unvisited_alt_30774_stored_30880 = glam_release!(__unvisited_alt_30774_stored_30880, glam_args)
                _G_size_30878 = glam_release!(_G_size_30878, glam_args)
                _frontier_stored_30875 = glam_release!(_frontier_stored_30875, glam_args)
                _frontier_stored_30877 = glam_release!(_frontier_stored_30877, glam_args)
                if __frontier_30747_use_dense_30872[]
                    ___frontier_30747_alt_30822_nnz_count_30826 = glam_release!(___frontier_30747_alt_30822_nnz_count_30826, glam_args)
                    __frontier_30747_alt_30822 = glam_release!(__frontier_30747_alt_30822, glam_args)
                    __frontier_30747_alt_30822 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(frontier, 0), finch_size(G, 1), ))
                    ___frontier_30747_alt_30822_nnz_count_30826 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ____frontier_30747_alt_30822_nnz_count_30826_local_34316 = Finch.Scalar{0, Int64}(0)
                    (__frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ___frontier_30747_alt_30822_nnz_count_30826, ) = kernel_02ac6465a04e47fbb111c3f077473052(frontier, G, _unvisited_alt_30774, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_in_dense_30777, H, W, bc_update, d, nS0, paths, unvisited, upd, __frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, ____frontier_30747_alt_30822_nnz_count_30826_local_34316, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                    ____frontier_30747_alt_30822_nnz_count_30826_local_34316 = glam_release!(____frontier_30747_alt_30822_nnz_count_30826_local_34316, glam_args)
                    __frontier_30747_use_dense_30872 = glam_release!(__frontier_30747_use_dense_30872, glam_args)
                    ___frontier_30747_alt_30822_stored_30882 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 0)
                    ___frontier_30747_alt_30822_stored_30883 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 1)
                    ___frontier_30747_alt_30822_size_30884 = glam_size(__frontier_30747_alt_30822, 0)
                    ___frontier_30747_alt_30822_size_30885 = glam_size(__frontier_30747_alt_30822, 1)
                    __frontier_30747_use_dense_30872 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __frontier_30747_to_sparse_30886 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__frontier_30747_alt_30822, __frontier_30747_to_sparse_30886, __frontier_30747_use_dense_30872, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d54ed70d76ab4b8d990aef719f345b10(___frontier_30747_alt_30822_stored_30882, ___frontier_30747_alt_30822_stored_30883, ___frontier_30747_alt_30822_size_30884, ___frontier_30747_alt_30822_size_30885, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_use_dense_30872, __frontier_30747_to_sparse_30886)
                    ___frontier_30747_alt_30822_size_30884 = glam_release!(___frontier_30747_alt_30822_size_30884, glam_args)
                    ___frontier_30747_alt_30822_size_30885 = glam_release!(___frontier_30747_alt_30822_size_30885, glam_args)
                    ___frontier_30747_alt_30822_stored_30882 = glam_release!(___frontier_30747_alt_30822_stored_30882, glam_args)
                    ___frontier_30747_alt_30822_stored_30883 = glam_release!(___frontier_30747_alt_30822_stored_30883, glam_args)
                    if __frontier_30747_to_sparse_30886[]
                        __frontier_30747_to_sparse_30886 = glam_release!(__frontier_30747_to_sparse_30886, glam_args)
                        _frontier_30747 = glam_release!(_frontier_30747, glam_args)
                        _frontier_30747 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1), ))
                        (__frontier_30747_alt_30822, __frontier_30747_use_dense_30872, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a05273090ba04c63bb5d2c8d9021a01d(__frontier_30747_alt_30822, __frontier_30747_use_dense_30872, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_30747, finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1))
                    else
                        __frontier_30747_to_sparse_30886 = glam_release!(__frontier_30747_to_sparse_30886, glam_args)
                    end
                else
                    _frontier_30747 = glam_release!(_frontier_30747, glam_args)
                    _frontier_30747 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(frontier, 0), finch_size(G, 1), ))
                    (__frontier_30747_alt_30822, __frontier_30747_use_dense_30872, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_47f69bcf941049d09be36fc9408d9565(frontier, G, _unvisited_alt_30774, __frontier_30747_alt_30822, __frontier_30747_use_dense_30872, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_alt_30758, _unvisited_in_dense_30777, H, W, bc_update, d, nS0, paths, unvisited, upd, _frontier_30747, finch_size(frontier, 0), finch_size(frontier, 1), finch_size(G, 1))
                end
                __frontier_30747_in_dense_30825 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_98a8c97f3dfc498188b2ba39cd371907(__frontier_30747_use_dense_30872, __frontier_30747_alt_30822, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_30747_in_dense_30825)
                __frontier_30747_use_dense_30872 = glam_release!(__frontier_30747_use_dense_30872, glam_args)
            end
        end
        __frontier_alt_30758_size_30764 = glam_size(_frontier_alt_30758, 0)
        __frontier_alt_30758_size_30765 = glam_size(_frontier_alt_30758, 1)
        if __frontier_30747_in_dense_30825[]
            __frontier_30747_stored_30766 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 0)
            __frontier_30747_stored_30767 = glam_nnz(__frontier_30747_alt_30822, ___frontier_30747_alt_30822_nnz_count_30826, 1)
            _frontier_est_30768 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_30763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d07bb383e7d348769902b7d67d5a0e77(__frontier_30747_stored_30766, __frontier_30747_stored_30767, __frontier_alt_30758_size_30764, __frontier_alt_30758_size_30765, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_30768, _frontier_use_dense_30763)
            __frontier_30747_stored_30766 = glam_release!(__frontier_30747_stored_30766, glam_args)
            __frontier_30747_stored_30767 = glam_release!(__frontier_30747_stored_30767, glam_args)
            __frontier_alt_30758_size_30764 = glam_release!(__frontier_alt_30758_size_30764, glam_args)
            __frontier_alt_30758_size_30765 = glam_release!(__frontier_alt_30758_size_30765, glam_args)
            _frontier_est_30768 = glam_release!(_frontier_est_30768, glam_args)
            if _frontier_use_dense_30763[]
                _frontier_alt_30758 = glam_release!(_frontier_alt_30758, glam_args)
                _frontier_alt_30758 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1), ))
                __frontier_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_30758_nnz_count_30762_local_34811 = Finch.Scalar{0, Int64}(0)
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_30758_nnz_count_30762, ) = kernel_e18383c3f436463784979dbb764698bc(__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_30758, __frontier_alt_30758_nnz_count_30762, ___frontier_alt_30758_nnz_count_30762_local_34811, finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1))
                ___frontier_alt_30758_nnz_count_30762_local_34811 = glam_release!(___frontier_alt_30758_nnz_count_30762_local_34811, glam_args)
                _frontier_use_dense_30763 = glam_release!(_frontier_use_dense_30763, glam_args)
                __frontier_alt_30758_stored_30769 = glam_nnz(_frontier_alt_30758, __frontier_alt_30758_nnz_count_30762, 0)
                __frontier_alt_30758_stored_30770 = glam_nnz(_frontier_alt_30758, __frontier_alt_30758_nnz_count_30762, 1)
                __frontier_alt_30758_nnz_count_30762 = glam_release!(__frontier_alt_30758_nnz_count_30762, glam_args)
                __frontier_alt_30758_size_30771 = glam_size(_frontier_alt_30758, 0)
                __frontier_alt_30758_size_30772 = glam_size(_frontier_alt_30758, 1)
                _frontier_use_dense_30763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_to_sparse_30773, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fd342391847446e7bedb11105bd96e54(__frontier_alt_30758_stored_30769, __frontier_alt_30758_stored_30770, __frontier_alt_30758_size_30771, __frontier_alt_30758_size_30772, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_30763, _frontier_to_sparse_30773)
                __frontier_alt_30758_size_30771 = glam_release!(__frontier_alt_30758_size_30771, glam_args)
                __frontier_alt_30758_size_30772 = glam_release!(__frontier_alt_30758_size_30772, glam_args)
                __frontier_alt_30758_stored_30769 = glam_release!(__frontier_alt_30758_stored_30769, glam_args)
                __frontier_alt_30758_stored_30770 = glam_release!(__frontier_alt_30758_stored_30770, glam_args)
                if _frontier_to_sparse_30773[]
                    _frontier_to_sparse_30773 = glam_release!(_frontier_to_sparse_30773, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1), ))
                    (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fef16282d4c042b18f5e32ee83cd7e88(__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1))
                else
                    _frontier_to_sparse_30773 = glam_release!(_frontier_to_sparse_30773, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1), ))
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fef16282d4c042b18f5e32ee83cd7e88(__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(__frontier_30747_alt_30822, 0), finch_size(__frontier_30747_alt_30822, 1))
            end
        else
            __frontier_30747_stored_30766 = glam_dimension_size(_frontier_30747, 0)
            __frontier_30747_stored_30767 = glam_dimension_size(_frontier_30747, 1)
            _frontier_est_30768 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _frontier_use_dense_30763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d07bb383e7d348769902b7d67d5a0e77(__frontier_30747_stored_30766, __frontier_30747_stored_30767, __frontier_alt_30758_size_30764, __frontier_alt_30758_size_30765, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_est_30768, _frontier_use_dense_30763)
            __frontier_30747_stored_30766 = glam_release!(__frontier_30747_stored_30766, glam_args)
            __frontier_30747_stored_30767 = glam_release!(__frontier_30747_stored_30767, glam_args)
            __frontier_alt_30758_size_30764 = glam_release!(__frontier_alt_30758_size_30764, glam_args)
            __frontier_alt_30758_size_30765 = glam_release!(__frontier_alt_30758_size_30765, glam_args)
            _frontier_est_30768 = glam_release!(_frontier_est_30768, glam_args)
            if _frontier_use_dense_30763[]
                _frontier_alt_30758 = glam_release!(_frontier_alt_30758, glam_args)
                _frontier_alt_30758 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_frontier_30747, 0), finch_size(_frontier_30747, 1), ))
                __frontier_alt_30758_nnz_count_30762 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___frontier_alt_30758_nnz_count_30762_local_35175 = Finch.Scalar{0, Int64}(0)
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, __frontier_alt_30758_nnz_count_30762, ) = kernel_a8ca75e70c9b45bdb63ea4913e850271(_frontier_30747, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_alt_30758, __frontier_alt_30758_nnz_count_30762, ___frontier_alt_30758_nnz_count_30762_local_35175, finch_size(_frontier_30747, 0), finch_size(_frontier_30747, 1))
                ___frontier_alt_30758_nnz_count_30762_local_35175 = glam_release!(___frontier_alt_30758_nnz_count_30762_local_35175, glam_args)
                _frontier_use_dense_30763 = glam_release!(_frontier_use_dense_30763, glam_args)
                __frontier_alt_30758_stored_30769 = glam_nnz(_frontier_alt_30758, __frontier_alt_30758_nnz_count_30762, 0)
                __frontier_alt_30758_stored_30770 = glam_nnz(_frontier_alt_30758, __frontier_alt_30758_nnz_count_30762, 1)
                __frontier_alt_30758_nnz_count_30762 = glam_release!(__frontier_alt_30758_nnz_count_30762, glam_args)
                __frontier_alt_30758_size_30771 = glam_size(_frontier_alt_30758, 0)
                __frontier_alt_30758_size_30772 = glam_size(_frontier_alt_30758, 1)
                _frontier_use_dense_30763 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _frontier_to_sparse_30773 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_to_sparse_30773, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_fd342391847446e7bedb11105bd96e54(__frontier_alt_30758_stored_30769, __frontier_alt_30758_stored_30770, __frontier_alt_30758_size_30771, __frontier_alt_30758_size_30772, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_use_dense_30763, _frontier_to_sparse_30773)
                __frontier_alt_30758_size_30771 = glam_release!(__frontier_alt_30758_size_30771, glam_args)
                __frontier_alt_30758_size_30772 = glam_release!(__frontier_alt_30758_size_30772, glam_args)
                __frontier_alt_30758_stored_30769 = glam_release!(__frontier_alt_30758_stored_30769, glam_args)
                __frontier_alt_30758_stored_30770 = glam_release!(__frontier_alt_30758_stored_30770, glam_args)
                if _frontier_to_sparse_30773[]
                    _frontier_to_sparse_30773 = glam_release!(_frontier_to_sparse_30773, glam_args)
                    frontier = glam_release!(frontier, glam_args)
                    frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_alt_30758, 0), finch_size(_frontier_alt_30758, 1), ))
                    (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_d37d5df0615f4c2d83b6fdb7b50226f3(_frontier_alt_30758, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_alt_30758, 0), finch_size(_frontier_alt_30758, 1))
                else
                    _frontier_to_sparse_30773 = glam_release!(_frontier_to_sparse_30773, glam_args)
                end
            else
                frontier = glam_release!(frontier, glam_args)
                frontier = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_frontier_30747, 0), finch_size(_frontier_30747, 1), ))
                (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_8b99528634ba4259bd40eaaf8bc0fcf9(_frontier_30747, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_alt_30758, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, nS0, paths, unvisited, upd, frontier, finch_size(_frontier_30747, 0), finch_size(_frontier_30747, 1))
            end
        end
        _frontier_in_dense_30761 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _frontier_use_dense_30763, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, ) = kernel_a3bb29a9cdfd40a6b52ffa11830ee63e(_frontier_use_dense_30763, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, _frontier_in_dense_30761)
        if _frontier_use_dense_30763[]
            _frontier_use_dense_30763 = glam_release!(_frontier_use_dense_30763, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35464 = Finch.Scalar{false, Bool}(false)
            (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_dfc9f17b9f5b404b81b0079a67eee852(_frontier_alt_30758, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35464, finch_size(_frontier_alt_30758, 0), finch_size(_frontier_alt_30758, 1))
            _nonempty_local_35464 = glam_release!(_nonempty_local_35464, glam_args)
        else
            _frontier_use_dense_30763 = glam_release!(_frontier_use_dense_30763, glam_args)
            nonempty = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _nonempty_local_35538 = Finch.Scalar{false, Bool}(false)
            (__frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, frontier, nS0, nonempty, paths, unvisited, upd, ) = kernel_6dbd0afccb594a6aad874dc0b8292903(frontier, __frontier_30747_alt_30822, __frontier_30747_in_dense_30825, _G_stored_30834, _G_stored_30849, _G_stored_30864, _G_stored_30879, _frontier_30747, _frontier_alt_30758, _frontier_in_dense_30761, _unvisited_alt_30774, _unvisited_in_dense_30777, G, H, W, bc_update, d, nS0, paths, unvisited, upd, nonempty, _nonempty_local_35538, finch_size(frontier, 0), finch_size(frontier, 1))
            _nonempty_local_35538 = glam_release!(_nonempty_local_35538, glam_args)
        end
    end
    nonempty = glam_release!(nonempty, glam_args)
    ___frontier_30747_alt_30822_nnz_count_30826 = glam_release!(___frontier_30747_alt_30822_nnz_count_30826, glam_args)
    __frontier_30747_alt_30822 = glam_release!(__frontier_30747_alt_30822, glam_args)
    _G_stored_30834 = glam_release!(_G_stored_30834, glam_args)
    _G_stored_30849 = glam_release!(_G_stored_30849, glam_args)
    _G_stored_30864 = glam_release!(_G_stored_30864, glam_args)
    _G_stored_30879 = glam_release!(_G_stored_30879, glam_args)
    _frontier_30747 = glam_release!(_frontier_30747, glam_args)
    _frontier_alt_30758 = glam_release!(_frontier_alt_30758, glam_args)
    _unvisited_alt_30774 = glam_release!(_unvisited_alt_30774, glam_args)
    _unvisited_nnz_count_30778 = glam_release!(_unvisited_nnz_count_30778, glam_args)
    frontier = glam_release!(frontier, glam_args)
    unvisited = glam_release!(unvisited, glam_args)
    if _frontier_in_dense_30761[]
        _frontier_in_dense_30761 = glam_release!(_frontier_in_dense_30761, glam_args)
    else
        _frontier_in_dense_30761 = glam_release!(_frontier_in_dense_30761, glam_args)
    end
    _unvisited_in_alt_30821 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__frontier_30747_in_dense_30825, _unvisited_in_alt_30821, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ccb0eed71dcc47fda0aa86be34889702(_unvisited_in_dense_30777, __frontier_30747_in_dense_30825, G, H, W, bc_update, d, nS0, paths, upd, _unvisited_in_alt_30821)
    _unvisited_in_dense_30777 = glam_release!(_unvisited_in_dense_30777, glam_args)
    if _unvisited_in_alt_30821[]
        _unvisited_in_alt_30821 = glam_release!(_unvisited_in_alt_30821, glam_args)
    else
        _unvisited_in_alt_30821 = glam_release!(_unvisited_in_alt_30821, glam_args)
    end
    if __frontier_30747_in_dense_30825[]
        __frontier_30747_in_dense_30825 = glam_release!(__frontier_30747_in_dense_30825, glam_args)
    else
        __frontier_30747_in_dense_30825 = glam_release!(__frontier_30747_in_dense_30825, glam_args)
    end
    _condition_30755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_condition_30755, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_a2b7ee5a4b0f44e68c7c3f614d301f10(bc_update, d, G, H, W, nS0, paths, upd, _condition_30755, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _init_arg_30888 = glam_size(W, 0)
    _init_arg_30889 = glam_size(W, 1)
    _W_alt_30887 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30888[]) * Int(_init_arg_30889[]))), Int(_init_arg_30889[])), Int(_init_arg_30888[])))
    _init_arg_30888 = glam_release!(_init_arg_30888, glam_args)
    _init_arg_30889 = glam_release!(_init_arg_30889, glam_args)
    __W_alt_30887_nnz_count_30891 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __W_alt_30887_nnz_count_30891 = glam_release!(__W_alt_30887_nnz_count_30891, glam_args)
    _W_in_dense_30890 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30887, _W_in_dense_30890, _condition_30755, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_30f8bcc314be415b842e7b6cc5de82f4(_W_alt_30887, _condition_30755, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_30890)
    _init_arg_30904 = glam_size(upd, 0)
    _init_arg_30905 = glam_size(upd, 1)
    _upd_alt_30903 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(0.0, fill(Float64(0.0), Int(_init_arg_30904[]) * Int(_init_arg_30905[]))), Int(_init_arg_30905[])), Int(_init_arg_30904[])))
    _init_arg_30904 = glam_release!(_init_arg_30904, glam_args)
    _init_arg_30905 = glam_release!(_init_arg_30905, glam_args)
    __upd_alt_30903_nnz_count_30907 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    __upd_alt_30903_nnz_count_30907 = glam_release!(__upd_alt_30903_nnz_count_30907, glam_args)
    _upd_in_dense_30906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_W_alt_30887, _W_in_dense_30890, _condition_30755, _upd_alt_30903, _upd_in_dense_30906, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4346a13baa59483485e458c76e964209(_W_alt_30887, _W_in_dense_30890, _condition_30755, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30906)
    while _condition_30755[]
        _condition_30755 = glam_release!(_condition_30755, glam_args)
        _H_size_30742 = glam_size(H, 1)
        _W_in_dense_30890 = glam_release!(_W_in_dense_30890, glam_args)
        _upd_in_dense_30906 = glam_release!(_upd_in_dense_30906, glam_args)
        _H_size_30743 = glam_size(H, 2)
        _H_slice_30741 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_30743[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_30742[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_30742[])))
        _init_arg_30756 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_30756_local_35738 = Finch.Scalar{0, Int64}(0)
        (_H_size_30742, _H_size_30743, _H_slice_30741, _W_alt_30887, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_82c67f3579ef4c9a9f8b737a3661c94b(d, _H_slice_30741, H, _H_size_30742, _H_size_30743, _W_alt_30887, _upd_alt_30903, G, W, bc_update, nS0, paths, upd, _init_arg_30756, __init_arg_30756_local_35738, finch_size(H, 1), finch_size(H, 2))
        __init_arg_30756_local_35738 = glam_release!(__init_arg_30756_local_35738, glam_args)
        _init_arg_30756 = glam_release!(_init_arg_30756, glam_args)
        __W_alt_30887_size_30893 = glam_size(_W_alt_30887, 0)
        __W_alt_30887_size_30894 = glam_size(_W_alt_30887, 1)
        __H_slice_30741_stored_30895 = glam_dimension_size(_H_slice_30741, 0)
        __H_slice_30741_stored_30896 = glam_dimension_size(_H_slice_30741, 1)
        _W_est_30897 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _W_use_dense_30892 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_30742, _H_size_30743, _H_slice_30741, _W_alt_30887, _W_use_dense_30892, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9c81adb8d6624bcab9366e240315272f(__H_slice_30741_stored_30895, __H_slice_30741_stored_30896, __W_alt_30887_size_30893, __W_alt_30887_size_30894, _H_size_30742, _H_size_30743, _H_slice_30741, _W_alt_30887, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _W_est_30897, _W_use_dense_30892)
        __H_slice_30741_stored_30895 = glam_release!(__H_slice_30741_stored_30895, glam_args)
        __H_slice_30741_stored_30896 = glam_release!(__H_slice_30741_stored_30896, glam_args)
        __W_alt_30887_size_30893 = glam_release!(__W_alt_30887_size_30893, glam_args)
        __W_alt_30887_size_30894 = glam_release!(__W_alt_30887_size_30894, glam_args)
        _W_est_30897 = glam_release!(_W_est_30897, glam_args)
        if _W_use_dense_30892[]
            _W_alt_30887 = glam_release!(_W_alt_30887, glam_args)
            _W_alt_30887 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30741, 0), finch_size(_H_slice_30741, 1), ))
            __W_alt_30887_nnz_count_30891 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            ___W_alt_30887_nnz_count_30891_local_35847 = Finch.Scalar{0, Int64}(0)
            (_H_size_30742, _H_size_30743, _W_alt_30887, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, __W_alt_30887_nnz_count_30891, ) = kernel_3e8fc5db9a7b463586772a60bf75f2dd(_H_slice_30741, bc_update, paths, _H_size_30742, _H_size_30743, _upd_alt_30903, G, H, W, d, nS0, upd, _W_alt_30887, __W_alt_30887_nnz_count_30891, ___W_alt_30887_nnz_count_30891_local_35847, finch_size(_H_slice_30741, 0), finch_size(_H_slice_30741, 1))
            ___W_alt_30887_nnz_count_30891_local_35847 = glam_release!(___W_alt_30887_nnz_count_30891_local_35847, glam_args)
            _H_slice_30741 = glam_release!(_H_slice_30741, glam_args)
            _W_use_dense_30892 = glam_release!(_W_use_dense_30892, glam_args)
            __W_alt_30887_stored_30898 = glam_nnz(_W_alt_30887, __W_alt_30887_nnz_count_30891, 0)
            __W_alt_30887_stored_30899 = glam_nnz(_W_alt_30887, __W_alt_30887_nnz_count_30891, 1)
            __W_alt_30887_nnz_count_30891 = glam_release!(__W_alt_30887_nnz_count_30891, glam_args)
            __W_alt_30887_size_30900 = glam_size(_W_alt_30887, 0)
            __W_alt_30887_size_30901 = glam_size(_W_alt_30887, 1)
            _W_use_dense_30892 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _W_to_sparse_30902 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_size_30742, _H_size_30743, _W_alt_30887, _W_to_sparse_30902, _W_use_dense_30892, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_9e9759edc99f4143a325ece4fb5911dd(__W_alt_30887_stored_30898, __W_alt_30887_stored_30899, __W_alt_30887_size_30900, __W_alt_30887_size_30901, _H_size_30742, _H_size_30743, _W_alt_30887, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _W_use_dense_30892, _W_to_sparse_30902)
            __W_alt_30887_size_30900 = glam_release!(__W_alt_30887_size_30900, glam_args)
            __W_alt_30887_size_30901 = glam_release!(__W_alt_30887_size_30901, glam_args)
            __W_alt_30887_stored_30898 = glam_release!(__W_alt_30887_stored_30898, glam_args)
            __W_alt_30887_stored_30899 = glam_release!(__W_alt_30887_stored_30899, glam_args)
            if _W_to_sparse_30902[]
                _W_to_sparse_30902 = glam_release!(_W_to_sparse_30902, glam_args)
                W = glam_release!(W, glam_args)
                W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_W_alt_30887, 0), finch_size(_W_alt_30887, 1), ))
                (_H_size_30742, _H_size_30743, _W_alt_30887, _W_use_dense_30892, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0a8bede1600049d6932d6cce4c8136e2(_W_alt_30887, _H_size_30742, _H_size_30743, _W_use_dense_30892, _upd_alt_30903, G, H, bc_update, d, nS0, paths, upd, W, finch_size(_W_alt_30887, 0), finch_size(_W_alt_30887, 1))
            else
                _W_to_sparse_30902 = glam_release!(_W_to_sparse_30902, glam_args)
            end
        else
            W = glam_release!(W, glam_args)
            W = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30741, 0), finch_size(_H_slice_30741, 1), ))
            (_H_size_30742, _H_size_30743, _W_alt_30887, _W_use_dense_30892, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0d836b2d0a944e4bb1da1d8f62a5e045(_H_slice_30741, bc_update, paths, _H_size_30742, _H_size_30743, _W_alt_30887, _W_use_dense_30892, _upd_alt_30903, G, H, d, nS0, upd, W, finch_size(_H_slice_30741, 0), finch_size(_H_slice_30741, 1))
            _H_slice_30741 = glam_release!(_H_slice_30741, glam_args)
        end
        _W_in_dense_30890 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_H_size_30742, _H_size_30743, _W_alt_30887, _W_in_dense_30890, _W_use_dense_30892, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_4e3e03ef6ab84adcab9e35584ab6c8a3(_W_use_dense_30892, _H_size_30742, _H_size_30743, _W_alt_30887, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _W_in_dense_30890)
        _H_slice_30744 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, fill(Bool(false), 0)), Int(_H_size_30743[]), Finch.PlusOneVector(zeros(Int64, Int(_H_size_30742[]) + 1)), Finch.PlusOneVector(Int64[])), Int(_H_size_30742[])))
        _H_size_30742 = glam_release!(_H_size_30742, glam_args)
        _H_size_30743 = glam_release!(_H_size_30743, glam_args)
        _init_arg_30757 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __init_arg_30757_local_36091 = Finch.Scalar{0, Int64}(0)
        (_H_slice_30744, _W_alt_30887, _W_in_dense_30890, _W_use_dense_30892, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_30fd0752e91149d8961a3a9d2349f3f3(d, _H_slice_30744, H, _W_alt_30887, _W_in_dense_30890, _W_use_dense_30892, _upd_alt_30903, G, W, bc_update, nS0, paths, upd, _init_arg_30757, __init_arg_30757_local_36091, finch_size(H, 1), finch_size(H, 2))
        __init_arg_30757_local_36091 = glam_release!(__init_arg_30757_local_36091, glam_args)
        _init_arg_30757 = glam_release!(_init_arg_30757, glam_args)
        if _W_use_dense_30892[]
            _W_use_dense_30892 = glam_release!(_W_use_dense_30892, glam_args)
            __upd_alt_30903_size_30909 = glam_size(_upd_alt_30903, 0)
            __upd_alt_30903_size_30910 = glam_size(_upd_alt_30903, 1)
            __H_slice_30744_stored_30911 = glam_dimension_size(_H_slice_30744, 0)
            __H_slice_30744_stored_30912 = glam_dimension_size(_H_slice_30744, 1)
            _upd_est_30913 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_30908 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30744, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ee7cec8ed11a4ac18c91cb2a500001ee(__H_slice_30744_stored_30911, __H_slice_30744_stored_30912, __upd_alt_30903_size_30909, __upd_alt_30903_size_30910, _H_slice_30744, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_30913, _upd_use_dense_30908)
            __H_slice_30744_stored_30911 = glam_release!(__H_slice_30744_stored_30911, glam_args)
            __H_slice_30744_stored_30912 = glam_release!(__H_slice_30744_stored_30912, glam_args)
            __upd_alt_30903_size_30909 = glam_release!(__upd_alt_30903_size_30909, glam_args)
            __upd_alt_30903_size_30910 = glam_release!(__upd_alt_30903_size_30910, glam_args)
            _upd_est_30913 = glam_release!(_upd_est_30913, glam_args)
            if _upd_use_dense_30908[]
                _upd_alt_30903 = glam_release!(_upd_alt_30903, glam_args)
                _upd_alt_30903 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30744, 0), finch_size(_H_slice_30744, 1), ))
                __upd_alt_30903_nnz_count_30907 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_30903_nnz_count_30907_local_36199 = Finch.Scalar{0, Int64}(0)
                (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_30903_nnz_count_30907, ) = kernel_5deec718f66247b299e4477b236bfcb7(_H_slice_30744, G, _W_alt_30887, _W_in_dense_30890, H, W, bc_update, d, nS0, paths, upd, _upd_alt_30903, __upd_alt_30903_nnz_count_30907, ___upd_alt_30903_nnz_count_30907_local_36199, finch_size(_H_slice_30744, 0), finch_size(_H_slice_30744, 1), finch_size(G, 1))
                ___upd_alt_30903_nnz_count_30907_local_36199 = glam_release!(___upd_alt_30903_nnz_count_30907_local_36199, glam_args)
                _H_slice_30744 = glam_release!(_H_slice_30744, glam_args)
                _upd_use_dense_30908 = glam_release!(_upd_use_dense_30908, glam_args)
                __upd_alt_30903_stored_30914 = glam_nnz(_upd_alt_30903, __upd_alt_30903_nnz_count_30907, 0)
                __upd_alt_30903_stored_30915 = glam_nnz(_upd_alt_30903, __upd_alt_30903_nnz_count_30907, 1)
                __upd_alt_30903_nnz_count_30907 = glam_release!(__upd_alt_30903_nnz_count_30907, glam_args)
                __upd_alt_30903_size_30916 = glam_size(_upd_alt_30903, 0)
                __upd_alt_30903_size_30917 = glam_size(_upd_alt_30903, 1)
                _upd_use_dense_30908 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_30918 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_to_sparse_30918, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_344bd28822df46a5af5f6e5e94f5c5bb(__upd_alt_30903_stored_30914, __upd_alt_30903_stored_30915, __upd_alt_30903_size_30916, __upd_alt_30903_size_30917, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_30908, _upd_to_sparse_30918)
                __upd_alt_30903_size_30916 = glam_release!(__upd_alt_30903_size_30916, glam_args)
                __upd_alt_30903_size_30917 = glam_release!(__upd_alt_30903_size_30917, glam_args)
                __upd_alt_30903_stored_30914 = glam_release!(__upd_alt_30903_stored_30914, glam_args)
                __upd_alt_30903_stored_30915 = glam_release!(__upd_alt_30903_stored_30915, glam_args)
                if _upd_to_sparse_30918[]
                    _upd_to_sparse_30918 = glam_release!(_upd_to_sparse_30918, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_30903, 0), finch_size(_upd_alt_30903, 1), ))
                    (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7e3b898c31b04dfeb0bb7a1cf8f220ee(_upd_alt_30903, _W_alt_30887, _W_in_dense_30890, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_30903, 0), finch_size(_upd_alt_30903, 1))
                else
                    _upd_to_sparse_30918 = glam_release!(_upd_to_sparse_30918, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30744, 0), finch_size(_H_slice_30744, 1), ))
                (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_use_dense_30908, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_0a5d0fa2819b4ad69a98f592b93a8912(_H_slice_30744, G, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_use_dense_30908, H, W, bc_update, d, nS0, paths, upd, finch_size(_H_slice_30744, 0), finch_size(_H_slice_30744, 1), finch_size(G, 1))
                _H_slice_30744 = glam_release!(_H_slice_30744, glam_args)
            end
            _upd_in_dense_30906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_in_dense_30906, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_358b3f19f0564710a34bf0cb45407920(_upd_use_dense_30908, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30906)
            _upd_use_dense_30908 = glam_release!(_upd_use_dense_30908, glam_args)
        else
            _W_use_dense_30892 = glam_release!(_W_use_dense_30892, glam_args)
            __upd_alt_30903_size_30920 = glam_size(_upd_alt_30903, 0)
            __upd_alt_30903_size_30921 = glam_size(_upd_alt_30903, 1)
            __H_slice_30744_stored_30922 = glam_dimension_size(_H_slice_30744, 0)
            __H_slice_30744_stored_30923 = glam_dimension_size(_H_slice_30744, 1)
            _upd_est_30924 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _upd_use_dense_30919 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_H_slice_30744, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_use_dense_30919, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_ee7cec8ed11a4ac18c91cb2a500001ee(__H_slice_30744_stored_30922, __H_slice_30744_stored_30923, __upd_alt_30903_size_30920, __upd_alt_30903_size_30921, _H_slice_30744, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _upd_est_30924, _upd_use_dense_30919)
            __H_slice_30744_stored_30922 = glam_release!(__H_slice_30744_stored_30922, glam_args)
            __H_slice_30744_stored_30923 = glam_release!(__H_slice_30744_stored_30923, glam_args)
            __upd_alt_30903_size_30920 = glam_release!(__upd_alt_30903_size_30920, glam_args)
            __upd_alt_30903_size_30921 = glam_release!(__upd_alt_30903_size_30921, glam_args)
            _upd_est_30924 = glam_release!(_upd_est_30924, glam_args)
            if _upd_use_dense_30919[]
                _upd_alt_30903 = glam_release!(_upd_alt_30903, glam_args)
                _upd_alt_30903 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_H_slice_30744, 0), finch_size(_H_slice_30744, 1), ))
                __upd_alt_30903_nnz_count_30907 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___upd_alt_30903_nnz_count_30907_local_36492 = Finch.Scalar{0, Int64}(0)
                (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, __upd_alt_30903_nnz_count_30907, ) = kernel_50c2b56a32604b9489f24a6b1056f8c4(_H_slice_30744, G, W, _W_alt_30887, _W_in_dense_30890, H, bc_update, d, nS0, paths, upd, _upd_alt_30903, __upd_alt_30903_nnz_count_30907, ___upd_alt_30903_nnz_count_30907_local_36492, finch_size(_H_slice_30744, 0), finch_size(_H_slice_30744, 1), finch_size(G, 1))
                ___upd_alt_30903_nnz_count_30907_local_36492 = glam_release!(___upd_alt_30903_nnz_count_30907_local_36492, glam_args)
                _H_slice_30744 = glam_release!(_H_slice_30744, glam_args)
                _upd_use_dense_30919 = glam_release!(_upd_use_dense_30919, glam_args)
                __upd_alt_30903_stored_30925 = glam_nnz(_upd_alt_30903, __upd_alt_30903_nnz_count_30907, 0)
                __upd_alt_30903_stored_30926 = glam_nnz(_upd_alt_30903, __upd_alt_30903_nnz_count_30907, 1)
                __upd_alt_30903_nnz_count_30907 = glam_release!(__upd_alt_30903_nnz_count_30907, glam_args)
                __upd_alt_30903_size_30927 = glam_size(_upd_alt_30903, 0)
                __upd_alt_30903_size_30928 = glam_size(_upd_alt_30903, 1)
                _upd_use_dense_30919 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _upd_to_sparse_30929 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_to_sparse_30929, _upd_use_dense_30919, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_344bd28822df46a5af5f6e5e94f5c5bb(__upd_alt_30903_stored_30925, __upd_alt_30903_stored_30926, __upd_alt_30903_size_30927, __upd_alt_30903_size_30928, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _upd_use_dense_30919, _upd_to_sparse_30929)
                __upd_alt_30903_size_30927 = glam_release!(__upd_alt_30903_size_30927, glam_args)
                __upd_alt_30903_size_30928 = glam_release!(__upd_alt_30903_size_30928, glam_args)
                __upd_alt_30903_stored_30925 = glam_release!(__upd_alt_30903_stored_30925, glam_args)
                __upd_alt_30903_stored_30926 = glam_release!(__upd_alt_30903_stored_30926, glam_args)
                if _upd_to_sparse_30929[]
                    _upd_to_sparse_30929 = glam_release!(_upd_to_sparse_30929, glam_args)
                    upd = glam_release!(upd, glam_args)
                    upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_upd_alt_30903, 0), finch_size(_upd_alt_30903, 1), ))
                    (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_use_dense_30919, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_7e3b898c31b04dfeb0bb7a1cf8f220ee(_upd_alt_30903, _W_alt_30887, _W_in_dense_30890, _upd_use_dense_30919, G, H, W, bc_update, d, nS0, paths, upd, finch_size(_upd_alt_30903, 0), finch_size(_upd_alt_30903, 1))
                else
                    _upd_to_sparse_30929 = glam_release!(_upd_to_sparse_30929, glam_args)
                end
            else
                upd = glam_release!(upd, glam_args)
                upd = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_H_slice_30744, 0), finch_size(_H_slice_30744, 1), ))
                (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_use_dense_30919, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_42a1c9f06e154e87a72498c0a0cc8c9b(_H_slice_30744, G, W, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_use_dense_30919, H, bc_update, d, nS0, paths, upd, finch_size(_H_slice_30744, 0), finch_size(_H_slice_30744, 1), finch_size(G, 1))
                _H_slice_30744 = glam_release!(_H_slice_30744, glam_args)
            end
            _upd_in_dense_30906 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_in_dense_30906, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_358b3f19f0564710a34bf0cb45407920(_upd_use_dense_30919, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, G, H, W, bc_update, d, nS0, paths, upd, _upd_in_dense_30906)
            _upd_use_dense_30919 = glam_release!(_upd_use_dense_30919, glam_args)
        end
        if _upd_in_dense_30906[]
            (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_in_dense_30906, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_94019384736e4a0aaafafbe0ea32b772(bc_update, _upd_alt_30903, paths, _W_alt_30887, _W_in_dense_30890, _upd_in_dense_30906, G, H, W, d, nS0, upd, finch_size(bc_update, 0), finch_size(bc_update, 1))
        else
            (_W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_in_dense_30906, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_e7d064b27715447d8e41ee7ff337d4bc(bc_update, upd, paths, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_in_dense_30906, G, H, W, d, nS0, finch_size(bc_update, 0), finch_size(bc_update, 1))
        end
        _d_30752 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_30755 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        glam_release!(d, glam_args)
        (_W_alt_30887, _W_in_dense_30890, _condition_30755, _upd_alt_30903, _upd_in_dense_30906, G, H, W, bc_update, d, nS0, paths, upd, ) = kernel_f7629f707f304b94b2e478ec06961e2d(d, _W_alt_30887, _W_in_dense_30890, _upd_alt_30903, _upd_in_dense_30906, G, H, W, bc_update, nS0, paths, upd, _d_30752, _condition_30755)
    end
    _condition_30755 = glam_release!(_condition_30755, glam_args)
    _W_alt_30887 = glam_release!(_W_alt_30887, glam_args)
    _upd_alt_30903 = glam_release!(_upd_alt_30903, glam_args)
    H = glam_release!(H, glam_args)
    W = glam_release!(W, glam_args)
    d = glam_release!(d, glam_args)
    paths = glam_release!(paths, glam_args)
    upd = glam_release!(upd, glam_args)
    if _W_in_dense_30890[]
        _W_in_dense_30890 = glam_release!(_W_in_dense_30890, glam_args)
    else
        _W_in_dense_30890 = glam_release!(_W_in_dense_30890, glam_args)
    end
    if _upd_in_dense_30906[]
        _upd_in_dense_30906 = glam_release!(_upd_in_dense_30906, glam_args)
    else
        _upd_in_dense_30906 = glam_release!(_upd_in_dense_30906, glam_args)
    end
    centrality = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _centrality_30750 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(bc_update, 1), ))
    _nS0_local_36826 = Finch.Scalar{0, Int64}(0)
    glam_release!(centrality, glam_args)
    (centrality, ) = kernel_15ff6994c1754e649fb1f66cc414dd1b(bc_update, nS0, centrality, _centrality_30750, _nS0_local_36826, finch_size(bc_update, 0), finch_size(bc_update, 1))
    _nS0_local_36826 = glam_release!(_nS0_local_36826, glam_args)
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
